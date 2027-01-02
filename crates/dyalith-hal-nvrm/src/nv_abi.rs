//! Exact R580 (580.x) Linux NVIDIA kernel driver (nvidia.ko / nvdriver nvidia_rs.ko)
//! RM + UVM ioctl ABI and Volta (GV100 / sm_70) hardware class definitions.
//!
//! Zero external crates, zero libcuda.so, zero libcublas.so.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::mem::size_of;

// ============================================================================
// Raw Linux syscall FFI (libc standard symbols only — GLIBC <= 2.34)
// ============================================================================
pub const O_RDWR: i32 = 2;
pub const O_CLOEXEC: i32 = 0o2000000;
pub const PROT_READ: i32 = 1;
pub const PROT_WRITE: i32 = 2;
pub const MAP_SHARED: i32 = 0x01;
pub const MAP_FIXED: i32 = 0x10;
pub const MAP_ANONYMOUS: i32 = 0x20;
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

pub fn last_errno() -> i32 {
    unsafe { *__errno_location() }
}

/// Linux `_IOWR('F', nr, size)` used by `/dev/nvidiactl` and `/dev/nvidia<N>`.
#[inline]
pub const fn nv_iowr_cmd(nr: u32, size: usize) -> u64 {
    (3u64 << 30) | (((size as u64) & 0x1FFF) << 16) | ((b'F' as u64) << 8) | ((nr as u64) & 0xFF)
}

// ============================================================================
// Escape / IOCTL Numbers
// ============================================================================
pub const NV_ESC_CARD_INFO: u32 = 200;
pub const NV_ESC_REGISTER_FD: u32 = 201;

pub const NV_ESC_RM_ALLOC_MEMORY: u32 = 0x27;
pub const NV_ESC_RM_FREE: u32 = 0x29;
pub const NV_ESC_RM_CONTROL: u32 = 0x2A;
pub const NV_ESC_RM_ALLOC: u32 = 0x2B;
pub const NV_ESC_RM_DUP_OBJECT: u32 = 0x34;
pub const NV_ESC_RM_MAP_MEMORY: u32 = 0x4E;
pub const NV_ESC_RM_UNMAP_MEMORY: u32 = 0x4F;
pub const NV_ESC_RM_MAP_MEMORY_DMA: u32 = 0x57;
pub const NV_ESC_RM_UNMAP_MEMORY_DMA: u32 = 0x58;

// UVM raw ioctl numbers (nvidia-uvm.ko switches directly on raw integer cmd!)
pub const UVM_INITIALIZE: u64 = 0x3000_0001;
pub const UVM_REGISTER_GPU_VASPACE: u64 = 25;
pub const UVM_UNREGISTER_GPU_VASPACE: u64 = 26;
pub const UVM_REGISTER_CHANNEL: u64 = 27;
pub const UVM_UNREGISTER_CHANNEL: u64 = 28;
pub const UVM_ENABLE_PEER_ACCESS: u64 = 29;
pub const UVM_DISABLE_PEER_ACCESS: u64 = 30;
pub const UVM_MAP_EXTERNAL_ALLOCATION: u64 = 33;
pub const UVM_FREE: u64 = 34;
pub const UVM_REGISTER_GPU: u64 = 37;
pub const UVM_UNREGISTER_GPU: u64 = 38;
pub const UVM_CREATE_EXTERNAL_RANGE: u64 = 73;
pub const UVM_MM_INITIALIZE: u64 = 75;

pub const UVM_GPU_MAPPING_TYPE_DEFAULT: u32 = 0;
pub const UVM_GPU_MAPPING_TYPE_READ_WRITE_ATOMIC: u32 = 1;
pub const UVM_GPU_MAPPING_TYPE_READ_WRITE: u32 = 2;

// ============================================================================
// NVIDIA RM Classes (Volta GV100 / sm_70)
// ============================================================================
pub const NV01_ROOT_CLIENT: u32 = 0x0000_0041;
pub const NV01_DEVICE_0: u32 = 0x0000_0080;
pub const NV20_SUBDEVICE_0: u32 = 0x0000_2080;
pub const NV50_P2P: u32 = 0x0000_503B;
pub const NV01_MEMORY_VIRTUAL: u32 = 0x0000_0070;
pub const NV1_MEMORY_SYSTEM: u32 = 0x0000_003E;
pub const NV1_MEMORY_USER: u32 = 0x0000_0040;
pub const NV01_MEMORY_SYSTEM_OS_DESCRIPTOR: u32 = 0x0000_0071;

pub const FERMI_VASPACE_A: u32 = 0x0000_90F1;
pub const FERMI_CONTEXT_SHARE_A: u32 = 0x0000_9067;
pub const KEPLER_CHANNEL_GROUP_A: u32 = 0x0000_A06C;

// Maxwell GM10x/GM20x (sm_50 / sm_52) classes verified from NVIDIA open-gpu-doc:
// clb06f.h, clb0b5.h, clb0c0.h, clb1c0.h.
pub const MAXWELL_CHANNEL_GPFIFO_A: u32 = 0x0000_B06F;
pub const MAXWELL_DMA_COPY_A: u32 = 0x0000_B0B5;
pub const MAXWELL_COMPUTE_A: u32 = 0x0000_B0C0;
pub const MAXWELL_COMPUTE_B: u32 = 0x0000_B1C0;

pub const PASCAL_CHANNEL_GPFIFO_A: u32 = 0x0000_C06F;
pub const PASCAL_DMA_COPY_A: u32 = 0x0000_C0B5;
pub const PASCAL_DMA_COPY_B: u32 = 0x0000_C1B5;
pub const PASCAL_COMPUTE_A: u32 = 0x0000_C0C0;
pub const PASCAL_COMPUTE_B: u32 = 0x0000_C1C0;

pub const VOLTA_USERMODE_A: u32 = 0x0000_C361;
pub const VOLTA_CHANNEL_GPFIFO_A: u32 = 0x0000_C36F;
pub const VOLTA_DMA_COPY_A: u32 = 0x0000_C3B5;
pub const VOLTA_COMPUTE_A: u32 = 0x0000_C3C0;

// Ampere GA100/GA102/GA103/GA104/GA106/GA107 (sm_80 / sm_86) classes verified against
// NVIDIA/open-gpu-doc: clc56f.h, clc6b5.h, clc7b5.h, clc6c0.h, clc7c0.h, and g_allclasses.h.
pub const AMPERE_USERMODE_A: u32 = 0x0000_C561;
pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0x0000_C56F;
pub const AMPERE_DMA_COPY_A: u32 = 0x0000_C6B5;
pub const AMPERE_DMA_COPY_B: u32 = 0x0000_C7B5;
pub const AMPERE_COMPUTE_A: u32 = 0x0000_C6C0;
pub const AMPERE_COMPUTE_B: u32 = 0x0000_C7C0;

// Ada Lovelace (sm_89) & Hopper RM classes (NVIDIA open-gpu-kernel-modules all-classes.h)
pub const HOPPER_CHANNEL_GPFIFO_A: u32 = 0x0000_C86F;
pub const HOPPER_DMA_COPY_A: u32 = 0x0000_C8B5;
pub const ADA_COMPUTE_A: u32 = 0x0000_C9C0;

// NVIDIA RM Classes (Turing TU10x/TU11x / sm_75, verified from NVIDIA/open-gpu-doc:
// clc46f.h, clc5b5.h, clc5c0.h)
pub const TURING_USERMODE_A: u32 = 0x0000_C461;
pub const TURING_CHANNEL_GPFIFO_A: u32 = 0x0000_C46F;
pub const TURING_DMA_COPY_A: u32 = 0x0000_C5B5;
pub const TURING_COMPUTE_A: u32 = 0x0000_C5C0;
// Hopper / Blackwell (sm_90 / sm_100 / sm_120)
pub const HOPPER_USERMODE_A: u32 = 0x0000_C661;
pub const BLACKWELL_USERMODE_A: u32 = 0x0000_C761;
pub const BLACKWELL_CHANNEL_GPFIFO_A: u32 = 0x0000_C96F;
pub const BLACKWELL_CHANNEL_GPFIFO_B: u32 = 0x0000_CA6F;
pub const BLACKWELL_DMA_COPY_A: u32 = 0x0000_C9B5;
pub const BLACKWELL_DMA_COPY_B: u32 = 0x0000_CAB5;
pub const BLACKWELL_COMPUTE_A: u32 = 0x0000_CDC0;
pub const BLACKWELL_COMPUTE_B: u32 = 0x0000_CEC0;

// RM Control Commands
pub const NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2: u32 = 0x0000_012B;
pub const NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2: u32 = 0x0000_0205;
pub const NV0080_CTRL_CMD_GPU_GET_CLASSLIST: u32 = 0x0080_0201;
pub const NV2080_CTRL_CMD_GPU_GET_GID_INFO: u32 = 0x2080_014A;
pub const NV2080_CTRL_CMD_GR_GET_INFO: u32 = 0x2080_1201;
pub const NV2080_CTRL_CMD_FB_GET_INFO: u32 = 0x2080_1301;
pub const NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE: u32 = 0x0000_0007;
pub const NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE: u32 = 0x0000_0009;
pub const NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE: u32 = 0x0000_0016;
pub const NV2080_CTRL_CMD_PERF_BOOST: u32 = 0x2080_200A;
pub const NVA06C_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xA06C_0101;
pub const NVA06F_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xA06F_0103;
pub const NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xC36F_0108;

// GR Info Indices (NV0080_CTRL_GR_INFO_INDEX_*)
pub const NV0080_CTRL_GR_INFO_INDEX_SHADER_PIPE_COUNT: u32 = 0x0000_0007;
pub const NV0080_CTRL_GR_INFO_INDEX_SHADER_PIPE_SUB_COUNT: u32 = 0x0000_0009;
pub const NV0080_CTRL_GR_INFO_INDEX_SM_VERSION: u32 = 0x0000_000C;
pub const NV0080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM: u32 = 0x0000_000D;
pub const NV0080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC: u32 = 0x0000_0020;

// P2P Capability Table & Bitflags (verified against R580 ctrl0000system.h)
pub const NV0000_CTRL_SYSTEM_MAX_ATTACHED_GPUS: usize = 32;
pub const NV0000_CTRL_SYSTEM_MAX_ATTACHED_GPUS_SQUARED: usize = 1024;
pub const NV0000_CTRL_P2P_CAPS_INDEX_TABLE_SIZE: usize = 9;
pub const NV0000_CTRL_SYSTEM_GET_P2P_CAPS_INVALID_PEER: u32 = 0xFFFF_FFFF;
pub const NV0000_CTRL_SYSTEM_GET_P2P_CAPS_WRITES_SUPPORTED: u32 = 1 << 0;
pub const NV0000_CTRL_SYSTEM_GET_P2P_CAPS_READS_SUPPORTED: u32 = 1 << 1;
pub const NV0000_CTRL_SYSTEM_GET_P2P_CAPS_PROP_SUPPORTED: u32 = 1 << 2;
pub const NV0000_CTRL_SYSTEM_GET_P2P_CAPS_NVLINK_SUPPORTED: u32 = 1 << 3;
pub const NV0000_CTRL_SYSTEM_GET_P2P_CAPS_ATOMICS_SUPPORTED: u32 = 1 << 4;
pub const NV0000_CTRL_SYSTEM_GET_P2P_CAPS_LOOPBACK_SUPPORTED: u32 = 1 << 5;
pub const NV0000_CTRL_SYSTEM_GET_P2P_CAPS_PCI_SUPPORTED: u32 = 1 << 6;
pub const NV0000_CTRL_SYSTEM_GET_P2P_CAPS_INDIRECT_WRITES_SUPPORTED: u32 = 1 << 7;
pub const NV0000_CTRL_SYSTEM_GET_P2P_CAPS_PCI_BAR1_SUPPORTED: u32 = 1 << 10;
pub const NV0000_CTRL_P2P_CAPS_INDEX_READ: usize = 0;
pub const NV0000_CTRL_P2P_CAPS_INDEX_WRITE: usize = 1;
pub const NV0000_CTRL_P2P_CAPS_INDEX_PCI: usize = 6;
pub const NV0000_CTRL_P2P_CAPS_INDEX_PCI_BAR1: usize = 8;

// Constants / Flags
pub const NV2080_ENGINE_TYPE_GRAPHICS: u32 = 1;
pub const NV2080_ENGINE_TYPE_COPY0: u32 = 0x09;
pub const NV2080_ENGINE_TYPE_COPY1: u32 = 0x0A;
pub const NV2080_ENGINE_TYPE_COPY2: u32 = 0x0B;
pub const NV2080_ENGINE_TYPE_COPY3: u32 = 0x0C;
pub const NV2080_ENGINE_TYPE_COPY4: u32 = 0x0D;
pub const NV2080_ENGINE_TYPE_COPY5: u32 = 0x0E;
pub const NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY: u32 = 2;
pub const NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED: u32 = 1 << 3;
pub const NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING: u32 = 1 << 6;
pub const NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC: u32 = 1;

pub const NVOS32_TYPE_IMAGE: u32 = 0;
pub const NVOS32_TYPE_NOTIFIER: u32 = 13;
pub const NVOS32_ATTR_PHYSICALITY_CONTIGUOUS: u32 = 2;
pub const NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS: u32 = 3;
pub const NVOS32_ATTR_PAGE_SIZE_HUGE: u32 = 3;
pub const NVOS32_ATTR_LOCATION_PCI: u32 = 1;
pub const NVOS32_ATTR_COHERENCY_UNCACHED: u32 = 0;
pub const NVOS32_ATTR_COHERENCY_CACHED: u32 = 1;
pub const NVOS32_ATTR_COHERENCY_WRITE_COMBINE: u32 = 2;
pub const NVOS32_ATTR_COHERENCY_WRITE_BACK: u32 = 5;
pub const NVOS32_ATTR2_GPU_CACHEABLE_YES: u32 = 1;
pub const NVOS32_ATTR2_GPU_CACHEABLE_NO: u32 = 2;
pub const NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB: u32 = 1;
pub const NVOS32_ATTR2_ZBC_PREFER_NO_ZBC: u32 = 1;
pub const NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT: u32 = 0x0000_0001;
pub const NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE: u32 = 0x0000_0100;
pub const NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED: u32 = 0x0000_4000;
pub const NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED: u32 = 0x0000_8000;
pub const NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM: u32 = 0x0001_0000;

pub const NVOS33_FLAGS_CACHING_TYPE_WRITECOMBINED: u32 = 2;
pub const NVOS46_FLAGS_PAGE_SIZE_4KB: u32 = 1;
pub const NVOS46_FLAGS_CACHE_SNOOP_ENABLE: u32 = 1;
pub const NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE: u32 = 1;

// Volta Hardware Method Offsets
pub const NVC361_NOTIFY_CHANNEL_PENDING: usize = 0x0090;
pub const NVC36F_USERD_GP_GET: usize = 0x0088;
pub const NVC36F_USERD_GP_PUT: usize = 0x008C;

// Subchannel 0: MAXWELL_CHANNEL_GPFIFO_A (0xB06F) / PASCAL_CHANNEL_GPFIFO_A (0xC06F) host semaphores
// Verified identical offsets/bits in clb06f.h & clc06f.h.
pub const NVC06F_SEMAPHOREA: u32 = 0x0010;
pub const NVC06F_SEMAPHOREB: u32 = 0x0014;
pub const NVC06F_SEMAPHOREC: u32 = 0x0018;
pub const NVC06F_SEMAPHORED: u32 = 0x001C;
// clb06f.h: MEM_OP_A/B removed on GM20x; MEM_OP_C (0x30) + MEM_OP_D (0x34) perform MEMBAR (5<<27).
pub const NVB06F_MEM_OP_C: u32 = 0x0030;
pub const NVB06F_MEM_OP_D: u32 = 0x0034;

// Subchannel 1: Maxwell 32-bit memory windows (clb0c0.h / clb1c0.h; Mesa nve4_compute.c uses 0xFE/0xFF<<24)
pub const NVB0C0_SET_SHADER_SHARED_MEMORY_WINDOW: u32 = 0x0214;
pub const NVB0C0_SET_SHADER_LOCAL_MEMORY_WINDOW: u32 = 0x077C;
pub const MAXWELL_SHARED_MEM_WINDOW_32: u32 = 0xFE00_0000;
pub const MAXWELL_LOCAL_MEM_WINDOW_32: u32 = 0xFF00_0000;

// Subchannel 0: VOLTA_CHANNEL_GPFIFO_A (0xC36F)
pub const NVC36F_NON_STALL_INTERRUPT: u32 = 0x0020;
pub const NVC36F_MEM_OP_A: u32 = 0x0028;
pub const NVC36F_MEM_OP_B: u32 = 0x002C;
pub const NVC36F_MEM_OP_C: u32 = 0x0030;
pub const NVC36F_MEM_OP_D: u32 = 0x0034;
pub const NVC36F_SEM_ADDR_LO: u32 = 0x005C;
pub const NVC36F_SEM_ADDR_HI: u32 = 0x0060;
pub const NVC36F_SEM_PAYLOAD_LO: u32 = 0x0064;
pub const NVC36F_SEM_PAYLOAD_HI: u32 = 0x0068;
pub const NVC36F_SEM_EXECUTE: u32 = 0x006C;
pub const NVC36F_WFI: u32 = 0x0078;

// Subchannel 1: VOLTA_COMPUTE_A (0xC3C0)
pub const NVC3C0_SET_OBJECT: u32 = 0x0000;
pub const NVC3C0_WAIT_FOR_IDLE: u32 = 0x0110;
pub const NVC3C0_INVALIDATE_SKED_CACHES: u32 = 0x0298;
pub const NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_A: u32 = 0x02A0;
pub const NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_B: u32 = 0x02A4;
pub const NVC3C0_SEND_PCAS_A: u32 = 0x02B4;
pub const NVC3C0_SEND_SIGNALING_PCAS_B: u32 = 0x02BC;
pub const NVC6C0_SEND_SIGNALING_PCAS2_B: u32 = 0x02C0;
pub const NVC6C0_SEND_SIGNALING_PCAS2_B_INVALIDATE_COPY_SCHEDULE: u32 = 0x3;
pub const NVC6C0_SEND_SIGNALING_PCAS2_B_PREFETCH_SCHEDULE: u32 = 0x9;
pub const NVC6C0_SEND_SIGNALING_PCAS2_B_INVALIDATE_PREFETCH_COPY_SCHEDULE: u32 = 0xA;
pub const NVC6C0_SEND_SIGNALING_PCAS2_B_INVALIDATE_PREFETCH_COPY_FORCE_REQUIRE_SCHEDULING: u32 = 0xB;
pub const NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: u32 = 0x02E4;
pub const NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B: u32 = 0x02E8;
pub const NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C: u32 = 0x02EC;
pub const NVC6C0_SET_SPA_VERSION: u32 = 0x0310;
pub const NVC3C0_SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
pub const NVC3C0_SET_SHADER_LOCAL_MEMORY_B: u32 = 0x0794;
pub const NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07B0;
pub const NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_B: u32 = 0x07B4;
pub const NVC0C0_SET_PROGRAM_REGION_A: u32 = 0x1608;
pub const NVC0C0_SET_PROGRAM_REGION_B: u32 = 0x160C;
pub const NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;

// Subchannel 4: VOLTA_DMA_COPY_A (0xC3B5)
pub const NVC3B5_SET_OBJECT: u32 = 0x0000;
pub const NVC3B5_SET_SEMAPHORE_A: u32 = 0x0240;
pub const NVC3B5_SET_SEMAPHORE_B: u32 = 0x0244;
pub const NVC3B5_SET_SEMAPHORE_PAYLOAD: u32 = 0x0248;
pub const NVC3B5_LAUNCH_DMA: u32 = 0x0300;
pub const NVC3B5_OFFSET_IN_UPPER: u32 = 0x0400;
pub const NVC3B5_OFFSET_IN_LOWER: u32 = 0x0404;
pub const NVC3B5_OFFSET_OUT_UPPER: u32 = 0x0408;
pub const NVC3B5_OFFSET_OUT_LOWER: u32 = 0x040C;
pub const NVC3B5_LINE_LENGTH_IN: u32 = 0x0418;

// ============================================================================
// Exact R580 Struct Definitions (all sizes verified by compile-time assertions)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct NvPciInfo {
    pub domain: u32,
    pub bus: u8,
    pub slot: u8,
    pub function: u8,
    pub _pad0: u8,
    pub vendor_id: u16,
    pub device_id: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct NvIoctlCardInfo {
    pub valid: u8,
    pub _pad0: [u8; 3],
    pub pci_info: NvPciInfo,
    pub gpu_id: u32,
    pub interrupt_line: u16,
    pub _pad1: u16,
    pub reg_address: u64,
    pub reg_size: u64,
    pub fb_address: u64,
    pub fb_size: u64,
    pub minor_number: u32,
    pub dev_name: [u8; 10],
    pub _pad2: [u8; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvIoctlRegisterFd {
    pub ctl_fd: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nvos00Parameters {
    pub hRoot: u32,
    pub hObjectParent: u32,
    pub hObjectOld: u32,
    pub status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nvos21Parameters {
    pub hRoot: u32,
    pub hObjectParent: u32,
    pub hObjectNew: u32,
    pub hClass: u32,
    pub pAllocParms: u64,
    pub paramsSize: u32,
    pub status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nvos33Parameters {
    pub hClient: u32,
    pub hDevice: u32,
    pub hMemory: u32,
    pub _pad0: u32,
    pub offset: u64,
    pub length: u64,
    pub pLinearAddress: u64,
    pub status: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvIoctlNvos33WithFd {
    pub params: Nvos33Parameters,
    pub fd: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nvos46Parameters {
    pub hClient: u32,
    pub hDevice: u32,
    pub hDma: u32,
    pub hMemory: u32,
    pub offset: u64,
    pub length: u64,
    pub flags: u32,
    pub flags2: u32,
    pub kindOverride: u32,
    pub _pad0: u32,
    pub dmaOffset: u64,
    pub status: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nvos54Parameters {
    pub hClient: u32,
    pub hObject: u32,
    pub cmd: u32,
    pub flags: u32,
    pub params: u64,
    pub paramsSize: u32,
    pub status: u32,
}

/// Exact R580 `NVOS55_PARAMETERS` for `NV_ESC_RM_DUP_OBJECT (0x34)` (28 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nvos55Parameters {
    pub hClient: u32,
    pub hParent: u32,
    pub hObject: u32,
    pub hClientSrc: u32,
    pub hObjectSrc: u32,
    pub flags: u32,
    pub status: u32,
}

/// Exact R580 `NV503B_BAR1_P2P_DMA_INFO` (16 bytes, `cl503b.h`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv503bBar1P2pDmaInfo {
    pub dma_address: u64,
    pub dma_size: u64,
}

/// Exact R580 (`580.95.05`) `NV503B_ALLOC_PARAMETERS` for `NV50_P2P (0x503B)` (72 bytes, `cl503b.h`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv503bAllocParameters {
    pub hSubDevice: u32,
    pub hPeerSubDevice: u32,
    pub subDevicePeerIdMask: u32,
    pub peerSubDevicePeerIdMask: u32,
    pub mailboxBar1Addr: u64,
    pub mailboxTotalSize: u32,
    pub flags: u32,
    pub subDeviceEgmPeerIdMask: u32,
    pub peerSubDeviceEgmPeerIdMask: u32,
    pub l2pBar1P2PDmaInfo: Nv503bBar1P2pDmaInfo,
    pub p2lBar1P2PDmaInfo: Nv503bBar1P2pDmaInfo,
}

/// Exact R580 `NV0000_CTRL_SYSTEM_GET_P2P_CAPS_V2_PARAMS` for `0x012B` (8348 bytes, `ctrl0000system.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Nv0000CtrlSystemGetP2pCapsV2Params {
    pub gpuIds: [u32; NV0000_CTRL_SYSTEM_MAX_ATTACHED_GPUS],
    pub gpuCount: u32,
    pub p2pCaps: u32,
    pub p2pOptimalReadCEs: u32,
    pub p2pOptimalWriteCEs: u32,
    pub p2pCapsStatus: [u8; NV0000_CTRL_P2P_CAPS_INDEX_TABLE_SIZE],
    pub _pad0: [u8; 3],
    pub busPeerIds: [u32; NV0000_CTRL_SYSTEM_MAX_ATTACHED_GPUS_SQUARED],
    pub busEgmPeerIds: [u32; NV0000_CTRL_SYSTEM_MAX_ATTACHED_GPUS_SQUARED],
}
impl Default for Nv0000CtrlSystemGetP2pCapsV2Params {
    fn default() -> Self {
        Self {
            gpuIds: [0u32; NV0000_CTRL_SYSTEM_MAX_ATTACHED_GPUS],
            gpuCount: 0,
            p2pCaps: 0,
            p2pOptimalReadCEs: 0,
            p2pOptimalWriteCEs: 0,
            p2pCapsStatus: [0u8; NV0000_CTRL_P2P_CAPS_INDEX_TABLE_SIZE],
            _pad0: [0u8; 3],
            busPeerIds: [NV0000_CTRL_SYSTEM_GET_P2P_CAPS_INVALID_PEER; NV0000_CTRL_SYSTEM_MAX_ATTACHED_GPUS_SQUARED],
            busEgmPeerIds: [NV0000_CTRL_SYSTEM_GET_P2P_CAPS_INVALID_PEER; NV0000_CTRL_SYSTEM_MAX_ATTACHED_GPUS_SQUARED],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv0080AllocParameters {
    pub deviceId: u32,
    pub hClientShare: u32,
    pub hTargetClient: u32,
    pub hTargetDevice: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub vaSpaceSize: u64,
    pub vaStartInternal: u64,
    pub vaLimitInternal: u64,
    pub vaMode: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv2080AllocParameters {
    pub subDeviceId: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvMemoryVirtualAllocationParams {
    pub offset: u64,
    pub limit: u64,
    pub hVASpace: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvMemoryAllocationParams {
    pub owner: u32,
    pub type_: u32,
    pub flags: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: i32,
    pub attr: u32,
    pub attr2: u32,
    pub format: u32,
    pub comprCovg: u32,
    pub zcullCovg: u32,
    pub _pad0: u32,
    pub rangeLo: u64,
    pub rangeHi: u64,
    pub size: u64,
    pub alignment: u64,
    pub offset: u64,
    pub limit: u64,
    pub address: u64,
    pub ctagOffset: u32,
    pub hVASpace: u32,
    pub internalflags: u32,
    pub tag: u32,
    pub numaNode: i32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvVaspaceAllocationParameters {
    pub index: u32,
    pub flags: u32,
    pub vaSize: u64,
    pub vaStartInternal: u64,
    pub vaLimitInternal: u64,
    pub bigPageSize: u32,
    pub _pad0: u32,
    pub vaBase: u64,
    pub pasid: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvChannelGroupAllocationParameters {
    pub hObjectError: u32,
    pub hObjectEccError: u32,
    pub hVASpace: u32,
    pub engineType: u32,
    pub bIsCallingContextVgpuPlugin: u8,
    pub _pad: [u8; 3],
}

/// R615+ (600.x / 615.x / 620.x) `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` (28 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvChannelGroupAllocationParametersR615 {
    pub hObjectError: u32,
    pub hObjectEccError: u32,
    pub hVASpace: u32,
    pub engineType: u32,
    pub bIsCallingContextVgpuPlugin: u8,
    pub _pad: [u8; 3],
    pub reserved: u32,
    pub internalFlags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nvb0b5AllocationParameters {
    pub version: u32,
    pub engineType: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvCtxshareAllocationParameters {
    pub hVASpace: u32,
    pub flags: u32,
    pub subctxId: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvMemoryDescParams {
    pub base: u64,
    pub size: u64,
    pub addressSpace: u32,
    pub cacheAttrib: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvChannelAllocParams {
    pub hObjectError: u32,
    pub hObjectBuffer: u32,
    pub gpFifoOffset: u64,
    pub gpFifoEntries: u32,
    pub flags: u32,
    pub hContextShare: u32,
    pub hVASpace: u32,
    pub hUserdMemory: [u32; 8],
    pub userdOffset: [u64; 8],
    pub engineType: u32,
    pub cid: u32,
    pub subDeviceId: u32,
    pub hObjectEccError: u32,
    pub instanceMem: NvMemoryDescParams,
    pub userdMem: NvMemoryDescParams,
    pub ramfcMem: NvMemoryDescParams,
    pub mthdbufMem: NvMemoryDescParams,
    pub hPhysChannelGroup: u32,
    pub internalFlags: u32,
    pub errorNotifierMem: NvMemoryDescParams,
    pub eccErrorNotifierMem: NvMemoryDescParams,
    pub processId: u32,
    pub subProcessId: u32,
    pub encryptIv: [u32; 3],
    pub decryptIv: [u32; 3],
    pub hmacNonce: [u32; 8],
    pub tpcConfigId: u32,
    pub _pad: u32,
}

/// R615+ (600.x / 615.x / 620.x) `NV_CHANNEL_ALLOC_PARAMS` (376 bytes: adds `hHandleVASpace` at offset 32).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvChannelAllocParamsR615 {
    pub hObjectError: u32,
    pub hObjectBuffer: u32,
    pub gpFifoOffset: u64,
    pub gpFifoEntries: u32,
    pub flags: u32,
    pub hContextShare: u32,
    pub hVASpace: u32,
    pub hHandleVASpace: u32,
    pub hUserdMemory: [u32; 8],
    pub _pad_userd: u32,
    pub userdOffset: [u64; 8],
    pub engineType: u32,
    pub cid: u32,
    pub subDeviceId: u32,
    pub hObjectEccError: u32,
    pub instanceMem: NvMemoryDescParams,
    pub userdMem: NvMemoryDescParams,
    pub ramfcMem: NvMemoryDescParams,
    pub mthdbufMem: NvMemoryDescParams,
    pub hPhysChannelGroup: u32,
    pub internalFlags: u32,
    pub errorNotifierMem: NvMemoryDescParams,
    pub eccErrorNotifierMem: NvMemoryDescParams,
    pub processId: u32,
    pub subProcessId: u32,
    pub encryptIv: [u32; 3],
    pub decryptIv: [u32; 3],
    pub hmacNonce: [u32; 8],
    pub tpcConfigId: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv2080CtrlGrInfo {
    pub index: u32,
    pub data: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv0080CtrlGrRouteInfo {
    pub flags: u32,
    pub _pad: u32,
    pub route: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv2080CtrlGrGetInfoParams {
    pub grInfoListSize: u32,
    pub _pad: u32,
    pub grInfoList: u64,
    pub grRouteInfo: Nv0080CtrlGrRouteInfo,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv0000CtrlGpuGetIdInfoV2Params {
    pub gpuId: u32,
    pub gpuFlags: u32,
    pub deviceInstance: u32,
    pub subDeviceInstance: u32,
    pub sliStatus: u32,
    pub boardId: u32,
    pub gpuInstance: u32,
    pub numaId: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv0080CtrlGpuGetClasslistParams {
    pub numClasses: u32,
    pub _pad: u32,
    pub classList: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Nv2080CtrlGpuGetGidInfoParams {
    pub index: u32,
    pub flags: u32,
    pub length: u32,
    pub data: [u8; 256],
}
impl Default for Nv2080CtrlGpuGetGidInfoParams {
    fn default() -> Self {
        Self { index: 0, flags: 0, length: 0, data: [0u8; 256] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv2080CtrlPerfBoostParams {
    pub flags: u32,
    pub duration: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nva06fCtrlGpfifoScheduleParams {
    pub bEnable: u8,
    pub bSkipSubmit: u8,
    pub bSkipEnable: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nvc36fCtrlGpfifoGetWorkSubmitTokenParams {
    pub workSubmitToken: u32,
}

// ============================================================================
// Exact R580 UVM Struct Definitions
// ============================================================================
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmInitializeParams {
    pub flags: u64,
    pub rmStatus: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmMmInitializeParams {
    pub uvmFd: i32,
    pub rmStatus: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmRegisterGpuParams {
    pub gpu_uuid: [u8; 16],
    pub numaEnabled: u8,
    pub _pad0: [u8; 3],
    pub numaNodeId: i32,
    pub rmCtrlFd: i32,
    pub hClient: u32,
    pub hSmcPartRef: u32,
    pub rmStatus: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmRegisterGpuVaspaceParams {
    pub gpuUuid: [u8; 16],
    pub rmCtrlFd: i32,
    pub hClient: u32,
    pub hVaSpace: u32,
    pub rmStatus: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmRegisterChannelParams {
    pub gpuUuid: [u8; 16],
    pub rmCtrlFd: i32,
    pub hClient: u32,
    pub hChannel: u32,
    pub _pad0: u32,
    pub base: u64,
    pub length: u64,
    pub rmStatus: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmCreateExternalRangeParams {
    pub base: u64,
    pub length: u64,
    pub rmStatus: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmGpuMappingAttributes {
    pub gpuUuid: [u8; 16],
    pub gpuMappingType: u32,
    pub gpuCachingType: u32,
    pub gpuFormatType: u32,
    pub gpuElementBits: u32,
    pub gpuCompressionType: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UvmMapExternalAllocationParams {
    pub base: u64,
    pub length: u64,
    pub offset: u64,
    pub perGpuAttributes: [UvmGpuMappingAttributes; 256],
    pub gpuAttributesCount: u64,
    pub rmCtrlFd: i32,
    pub hClient: u32,
    pub hMemory: u32,
    pub rmStatus: u32,
}
impl Default for UvmMapExternalAllocationParams {
    fn default() -> Self {
        Self {
            base: 0,
            length: 0,
            offset: 0,
            perGpuAttributes: [UvmGpuMappingAttributes::default(); 256],
            gpuAttributesCount: 0,
            rmCtrlFd: -1,
            hClient: 0,
            hMemory: 0,
            rmStatus: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmFreeParams {
    pub base: u64,
    pub length: u64,
    pub rmStatus: u32,
    pub _pad: u32,
}

/// R615+ (600.x / 615.x / 620.x) `UVM_FREE_PARAMS` (16 bytes; `length` removed).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmFreeParamsR615 {
    pub base: u64,
    pub rmStatus: u32,
    pub _pad: u32,
}

/// Parse the installed Linux NVIDIA kernel module major version from `/proc/driver/nvidia/version`.
/// Returns `Some(580)` on R580 Volta systems or `Some(620)` on R620 Blackwell systems.
pub fn detect_nv_driver_major() -> Option<u32> {
    let text = std::fs::read_to_string("/proc/driver/nvidia/version").ok()?;
    parse_nv_driver_major(&text)
}

pub fn parse_nv_driver_major(version_text: &str) -> Option<u32> {
    for line in version_text.lines() {
        if !line.contains("NVRM") && !line.contains("Module") {
            continue;
        }
        for tok in line.split_whitespace() {
            let mut parts = tok.split('.');
            if let (Some(maj_s), Some(min_s)) = (parts.next(), parts.next()) {
                if !min_s.is_empty() && min_s.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(maj) = maj_s.parse::<u32>() {
                        if maj >= 400 {
                            return Some(maj);
                        }
                    }
                }
            }
        }
    }
    None
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmEnablePeerAccessParams {
    pub gpuUuidA: [u8; 16],
    pub gpuUuidB: [u8; 16],
    pub rmStatus: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmDisablePeerAccessParams {
    pub gpuUuidA: [u8; 16],
    pub gpuUuidB: [u8; 16],
    pub rmStatus: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmUnregisterChannelParams {
    pub hClient: u32,
    pub hChannel: u32,
    pub rmStatus: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmUnregisterGpuVaspaceParams {
    pub gpuUuid: [u8; 16],
    pub rmStatus: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UvmUnregisterGpuParams {
    pub gpu_uuid: [u8; 16],
    pub rmStatus: u32,
}

/// `NV2080_CTRL_FB_GET_INFO_PARAMS` (16 bytes, `ctrl2080fb.h`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Nv2080CtrlFbGetInfoParams {
    pub fbInfoListSize: u32,
    pub _pad: u32,
    pub fbInfoList: u64,
}

// ============================================================================
// Compile-time ABI size verification against R580 headers!
// ============================================================================
const _: () = {
    assert!(size_of::<NvIoctlCardInfo>() == 72);
    assert!(size_of::<NvIoctlRegisterFd>() == 4);
    assert!(size_of::<Nvos00Parameters>() == 16);
    assert!(size_of::<Nvos21Parameters>() == 32);
    assert!(size_of::<Nvos33Parameters>() == 48);
    assert!(size_of::<NvIoctlNvos33WithFd>() == 56);
    assert!(size_of::<Nvos46Parameters>() == 64);
    assert!(size_of::<Nvos54Parameters>() == 32);
    assert!(size_of::<Nvos55Parameters>() == 28);
    assert!(size_of::<Nv503bBar1P2pDmaInfo>() == 16);
    assert!(size_of::<Nv503bAllocParameters>() == 72);
    assert!(size_of::<Nv0000CtrlSystemGetP2pCapsV2Params>() == 8348);
    assert!(size_of::<Nv0080AllocParameters>() == 56);
    assert!(size_of::<Nv2080AllocParameters>() == 4);
    assert!(size_of::<NvMemoryVirtualAllocationParams>() == 24);
    assert!(size_of::<NvMemoryAllocationParams>() == 128);
    assert!(size_of::<NvVaspaceAllocationParameters>() == 56);
    assert!(size_of::<NvChannelGroupAllocationParameters>() == 20);
    assert!(size_of::<NvChannelGroupAllocationParametersR615>() == 28);
    assert!(size_of::<NvCtxshareAllocationParameters>() == 12);
    assert!(size_of::<NvMemoryDescParams>() == 24);
    assert!(size_of::<NvChannelAllocParams>() == 368);
    assert!(size_of::<NvChannelAllocParamsR615>() == 376);
    assert!(size_of::<Nv2080CtrlGrInfo>() == 8);
    assert!(size_of::<Nv0080CtrlGrRouteInfo>() == 16);
    assert!(size_of::<Nv2080CtrlGrGetInfoParams>() == 32);
    assert!(size_of::<Nv2080CtrlFbGetInfoParams>() == 16);
    assert!(size_of::<Nv0000CtrlGpuGetIdInfoV2Params>() == 32);
    assert!(size_of::<Nv0080CtrlGpuGetClasslistParams>() == 16);
    assert!(size_of::<Nv2080CtrlGpuGetGidInfoParams>() == 268);
    assert!(size_of::<Nv2080CtrlPerfBoostParams>() == 8);
    assert!(size_of::<Nva06fCtrlGpfifoScheduleParams>() == 3);
    assert!(size_of::<Nvc36fCtrlGpfifoGetWorkSubmitTokenParams>() == 4);
    assert!(size_of::<UvmInitializeParams>() == 16);
    assert!(size_of::<UvmMmInitializeParams>() == 8);
    assert!(size_of::<UvmRegisterGpuParams>() == 40);
    assert!(size_of::<UvmRegisterGpuVaspaceParams>() == 32);
    assert!(size_of::<UvmRegisterChannelParams>() == 56);
    assert!(size_of::<UvmCreateExternalRangeParams>() == 24);
    assert!(size_of::<UvmGpuMappingAttributes>() == 36);
    assert!(size_of::<UvmMapExternalAllocationParams>() == 9264);
    assert!(size_of::<UvmFreeParams>() == 24);
    assert!(size_of::<UvmFreeParamsR615>() == 16);
    assert!(size_of::<UvmEnablePeerAccessParams>() == 36);
    assert!(size_of::<UvmDisablePeerAccessParams>() == 36);
    assert!(size_of::<UvmUnregisterChannelParams>() == 12);
    assert!(size_of::<UvmUnregisterGpuVaspaceParams>() == 20);
    assert!(size_of::<UvmUnregisterGpuParams>() == 20);
};
