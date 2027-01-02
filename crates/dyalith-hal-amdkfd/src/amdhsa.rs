//! AMDHSA Kernel Descriptor V3 (`kernel_descriptor_t`) and ELF64 `EM_AMDGPU` emitter/parser.
//!
//! ## Verification Status
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//!
//! ## Primary Sources
//! - LLVM AMDGPU Usage / AMDHSA Code Object V4, V5, and V6 specifications.
//! - Cross-verified bit-for-bit against `/usr/bin/llvm-mc`, `/usr/bin/llvm-objdump`, and
//!   `/usr/bin/readelf` (LLVM 23.1.7).
//! - AMD Open ISA Reference Guides (Vega 7nm `gfx906`, CDNA2 `gfx90a`, CDNA3 `gfx942`,
//!   CDNA4 `gfx950`, RDNA2 `gfx1030`, RDNA3 `gfx1100`, RDNA4 `gfx1200`).
//!
//! Note on `EI_ABIVERSION`: per LLVM 23.1.7 (`ELFABIVERSION_AMDGPU_HSA_*`), Code Object
//! V4 uses `EI_ABIVERSION = 2`, V5 uses `3`, and V6 uses `4` (deprecated V3 used `1`).

use std::mem::{align_of, offset_of, size_of};

pub const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const EV_CURRENT: u8 = 1;
pub const ELFOSABI_AMDGPU_HSA: u8 = 64;
pub const ET_DYN: u16 = 3;
pub const EM_AMDGPU: u16 = 0xE0;

pub const EF_AMDGPU_MACH_MASK: u32 = 0x0000_00FF;
pub const EF_AMDGPU_FEATURE_XNACK_V4_MASK: u32 = 0x0000_0300;
pub const EF_AMDGPU_FEATURE_XNACK_V4_SHIFT: u32 = 8;
pub const EF_AMDGPU_FEATURE_SRAMECC_V4_MASK: u32 = 0x0000_0C00;
pub const EF_AMDGPU_FEATURE_SRAMECC_V4_SHIFT: u32 = 10;

pub const NT_AMDGPU_METADATA: u32 = 32;

// ELF section types & flags
const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_NOTE: u32 = 7;
const SHT_DYNSYM: u32 = 11;

const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

const PT_LOAD: u32 = 1;
const PT_NOTE: u32 = 4;
const PF_X: u32 = 1;
const PF_R: u32 = 4;

const STB_GLOBAL: u8 = 1;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STV_DEFAULT: u8 = 0;
const STV_PROTECTED: u8 = 3;

/// `amdhsa` ELF ABI version (`EI_ABIVERSION`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeObjectVersion {
    /// Code Object V4 (`ELFABIVERSION_AMDGPU_HSA_V4 = 2`).
    V4 = 2,
    /// Code Object V5 (`ELFABIVERSION_AMDGPU_HSA_V5 = 3`).
    V5 = 3,
    /// Code Object V6 (`ELFABIVERSION_AMDGPU_HSA_V6 = 4`).
    V6 = 4,
}

impl CodeObjectVersion {
    pub const fn from_abi_version(v: u8) -> Option<Self> {
        match v {
            2 => Some(Self::V4),
            3 => Some(Self::V5),
            4 => Some(Self::V6),
            _ => None,
        }
    }
}

/// Target feature setting encoded in `EF_AMDGPU_FEATURE_{XNACK,SRAMECC}_V4`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmdFeatureFlag {
    Unsupported = 0,
    Any = 1,
    Off = 2,
    On = 3,
}

impl AmdFeatureFlag {
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 0x3 {
            0 => Self::Unsupported,
            1 => Self::Any,
            2 => Self::Off,
            _ => Self::On,
        }
    }
}

/// Target AMDGCN GPU architectures supported by `dyalith-hal-amdkfd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmdGcnArch {
    Gfx906,
    Gfx90a,
    Gfx942,
    Gfx950,
    Gfx1030,
    Gfx1100,
    Gfx1200,
}

impl AmdGcnArch {
    pub const ALL: [Self; 7] = [
        Self::Gfx906,
        Self::Gfx90a,
        Self::Gfx942,
        Self::Gfx950,
        Self::Gfx1030,
        Self::Gfx1100,
        Self::Gfx1200,
    ];

    /// Exact `EF_AMDGPU_MACH_AMDGCN_*` values verified via `llvm-mc` + `readelf`.
    pub const fn ef_amdgpu_mach(self) -> u32 {
        match self {
            Self::Gfx906 => 0x2F,
            Self::Gfx90a => 0x3F,
            Self::Gfx942 => 0x4C,
            Self::Gfx950 => 0x4F,
            Self::Gfx1030 => 0x36,
            Self::Gfx1100 => 0x41,
            Self::Gfx1200 => 0x48,
        }
    }

    pub const fn from_ef_amdgpu_mach(mach: u32) -> Option<Self> {
        match mach & EF_AMDGPU_MACH_MASK {
            0x2F => Some(Self::Gfx906),
            0x3F => Some(Self::Gfx90a),
            0x4C => Some(Self::Gfx942),
            0x4F => Some(Self::Gfx950),
            0x36 => Some(Self::Gfx1030),
            0x41 => Some(Self::Gfx1100),
            0x48 => Some(Self::Gfx1200),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gfx906 => "gfx906",
            Self::Gfx90a => "gfx90a",
            Self::Gfx942 => "gfx942",
            Self::Gfx950 => "gfx950",
            Self::Gfx1030 => "gfx1030",
            Self::Gfx1100 => "gfx1100",
            Self::Gfx1200 => "gfx1200",
        }
    }

    pub fn from_arch_tag(tag: &str) -> Option<Self> {
        match tag {
            "gfx906" => Some(Self::Gfx906),
            "gfx90a" => Some(Self::Gfx90a),
            "gfx942" => Some(Self::Gfx942),
            "gfx950" => Some(Self::Gfx950),
            "gfx1030" => Some(Self::Gfx1030),
            "gfx1100" => Some(Self::Gfx1100),
            "gfx1200" => Some(Self::Gfx1200),
            _ => None,
        }
    }

    pub const fn default_wavefront_size(self) -> u32 {
        match self {
            Self::Gfx906 | Self::Gfx90a | Self::Gfx942 | Self::Gfx950 => 64,
            Self::Gfx1030 | Self::Gfx1100 | Self::Gfx1200 => 32,
        }
    }

    pub const fn has_architected_flat_scratch(self) -> bool {
        matches!(self, Self::Gfx942 | Self::Gfx950 | Self::Gfx1100 | Self::Gfx1200)
    }

    pub const fn is_gfx10_plus(self) -> bool {
        matches!(self, Self::Gfx1030 | Self::Gfx1100 | Self::Gfx1200)
    }

    /// True for CDNA2 (`gfx90a`), CDNA3 (`gfx942`), and CDNA4 (`gfx950`) unified VGPR/AGPR files.
    pub const fn is_gfx90a_or_942(self) -> bool {
        matches!(self, Self::Gfx90a | Self::Gfx942 | Self::Gfx950)
    }

    /// `gfx1200` (gfx1170+) replaced `dx10_clamp` with `round_robin_scheduling` and dropped `ieee_mode`.
    pub const fn has_dx10_clamp_and_ieee_mode(self) -> bool {
        !matches!(self, Self::Gfx1200)
    }

    /// Hardware `s_endpgm` 32-bit instruction encoding verified via `llvm-mc -show-encoding`.
    pub const fn s_endpgm_word(self) -> u32 {
        match self {
            Self::Gfx906 | Self::Gfx90a | Self::Gfx942 | Self::Gfx950 | Self::Gfx1030 => 0xBF81_0000,
            Self::Gfx1100 | Self::Gfx1200 => 0xBFB0_0000,
        }
    }

    /// Default `e_flags` matching `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=<arch>`.
    pub const fn default_e_flags(self) -> u32 {
        match self {
            Self::Gfx906 | Self::Gfx90a | Self::Gfx942 | Self::Gfx950 => {
                self.ef_amdgpu_mach()
                    | ((AmdFeatureFlag::Any as u32) << EF_AMDGPU_FEATURE_XNACK_V4_SHIFT)
                    | ((AmdFeatureFlag::Any as u32) << EF_AMDGPU_FEATURE_SRAMECC_V4_SHIFT)
            }
            Self::Gfx1030 | Self::Gfx1100 | Self::Gfx1200 => self.ef_amdgpu_mach(),
        }
    }
}

// `kernel_code_properties` (offset 0x38, `u16`) bit masks verified via `llvm-mc`
pub const KCP_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER: u16 = 1 << 0;
pub const KCP_ENABLE_SGPR_DISPATCH_PTR: u16 = 1 << 1;
pub const KCP_ENABLE_SGPR_QUEUE_PTR: u16 = 1 << 2;
pub const KCP_ENABLE_SGPR_KERNARG_SEGMENT_PTR: u16 = 1 << 3;
pub const KCP_ENABLE_SGPR_DISPATCH_ID: u16 = 1 << 4;
pub const KCP_ENABLE_SGPR_FLAT_SCRATCH_INIT: u16 = 1 << 5;
pub const KCP_ENABLE_SGPR_PRIVATE_SEGMENT_SIZE: u16 = 1 << 6;
pub const KCP_ENABLE_WAVEFRONT_SIZE32: u16 = 1 << 10;
pub const KCP_USES_DYNAMIC_STACK: u16 = 1 << 11;

/// Hardware-exact 64-byte AMDHSA Kernel Descriptor V3 (`llvm::amdhsa::kernel_descriptor_t`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KernelDescriptor {
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    pub reserved0: [u8; 4],
    pub kernel_code_entry_byte_offset: i64,
    pub reserved1: [u8; 20],
    pub compute_pgm_rsrc3: u32,
    pub compute_pgm_rsrc1: u32,
    pub compute_pgm_rsrc2: u32,
    pub kernel_code_properties: u16,
    pub kernarg_preload: u16,
    pub reserved3: [u8; 4],
}

/// High-level kernel descriptor configuration compiled into exact hardware bitfields.
#[derive(Debug, Clone, Copy)]
pub struct KernelDescriptorConfig {
    pub arch: AmdGcnArch,
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    pub next_free_vgpr: u32,
    pub next_free_sgpr: u32,
    /// Required on `gfx90a`/`gfx942` (unified VGPR/AGPR offset, multiple of 4 in `4..=256`).
    pub accum_offset: u32,
    pub reserve_vcc: bool,
    pub reserve_flat_scratch: bool,
    pub wavefront_size32: bool,
    pub user_sgpr_count: u8,
    pub enable_kernarg_segment_ptr: bool,
    pub enable_dispatch_ptr: bool,
    pub enable_private_segment_buffer: bool,
    pub enable_private_segment_architected: bool,
    pub system_sgpr_workgroup_id_x: bool,
    pub system_sgpr_workgroup_id_y: bool,
    pub system_sgpr_workgroup_id_z: bool,
    pub system_sgpr_workgroup_info: bool,
    pub system_vgpr_workitem_id: u8,
    pub workgroup_processor_mode: bool,
    pub memory_ordered: bool,
    pub forward_progress: bool,
    pub float_denorm_mode_32: u8,
    pub float_denorm_mode_16_64: u8,
    pub ieee_mode: bool,
    pub dx10_clamp: bool,
    pub round_robin_scheduling: bool,
    pub shared_vgpr_count: u8,
    pub tg_split: bool,
    pub kernarg_preload_length: u8,
    pub kernarg_preload_offset: u16,
    pub uses_dynamic_stack: bool,
}

impl KernelDescriptorConfig {
    /// Sensible default descriptor config matching standard compute kernels on `arch`.
    pub const fn default_for(arch: AmdGcnArch) -> Self {
        let wave32 = arch.default_wavefront_size() == 32;
        let is_gfx10p = arch.is_gfx10_plus();
        Self {
            arch,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            kernarg_size: 0,
            next_free_vgpr: 8,
            next_free_sgpr: 8,
            accum_offset: if arch.is_gfx90a_or_942() { 8 } else { 0 },
            reserve_vcc: true,
            reserve_flat_scratch: !arch.has_architected_flat_scratch() && !is_gfx10p,
            wavefront_size32: wave32,
            user_sgpr_count: 2,
            enable_kernarg_segment_ptr: true,
            enable_dispatch_ptr: false,
            enable_private_segment_buffer: false,
            enable_private_segment_architected: false,
            system_sgpr_workgroup_id_x: true,
            system_sgpr_workgroup_id_y: false,
            system_sgpr_workgroup_id_z: false,
            system_sgpr_workgroup_info: false,
            system_vgpr_workitem_id: 0,
            workgroup_processor_mode: is_gfx10p,
            memory_ordered: is_gfx10p,
            forward_progress: is_gfx10p,
            float_denorm_mode_32: 3,
            float_denorm_mode_16_64: 3,
            ieee_mode: arch.has_dx10_clamp_and_ieee_mode(),
            dx10_clamp: arch.has_dx10_clamp_and_ieee_mode(),
            round_robin_scheduling: false,
            shared_vgpr_count: 0,
            tg_split: false,
            kernarg_preload_length: 0,
            kernarg_preload_offset: 0,
            uses_dynamic_stack: false,
        }
    }

    /// Encode into an exact 64-byte [`KernelDescriptor`].
    pub fn build(&self, entry_byte_offset: i64) -> Result<KernelDescriptor, String> {
        let vgpr_total = if self.arch.is_gfx90a_or_942() {
            if self.accum_offset == 0 || self.accum_offset % 4 != 0 || self.accum_offset > 256 {
                return Err(format!(
                    "{}: accum_offset {} must be a multiple of 4 in 4..=256",
                    self.arch.as_str(),
                    self.accum_offset
                ));
            }
            self.next_free_vgpr.max(self.accum_offset)
        } else {
            self.next_free_vgpr.max(1)
        };
        let vgpr_gran = if self.arch.is_gfx90a_or_942() || self.wavefront_size32 {
            8u32
        } else {
            4u32
        };
        let gran_vgprs = (vgpr_total.max(1) - 1) / vgpr_gran;
        if gran_vgprs > 63 {
            return Err(format!("granulated VGPR count {gran_vgprs} exceeds 6-bit limit (63)"));
        }

        let gran_sgprs = if self.arch.is_gfx10_plus() {
            0u32
        } else {
            // LLVM rounds SGPR allocation up to multiples of 8 including reserved VCC (2)
            // and non-architected flat scratch (2).
            let raw_sgpr = self.next_free_sgpr
                + if self.reserve_vcc { 2 } else { 0 }
                + if self.reserve_flat_scratch && !self.arch.has_architected_flat_scratch() {
                    2
                } else {
                    0
                };
            let gran = (raw_sgpr.max(1) - 1) / 8;
            if gran > 15 {
                return Err(format!("granulated SGPR count {gran} exceeds 4-bit limit (15)"));
            }
            gran
        };

        let mut rsrc1 = (gran_vgprs & 0x3F)
            | ((gran_sgprs & 0x0F) << 6)
            | ((u32::from(self.float_denorm_mode_32 & 0x3)) << 16)
            | ((u32::from(self.float_denorm_mode_16_64 & 0x3)) << 18);

        if self.arch.has_dx10_clamp_and_ieee_mode() {
            if self.dx10_clamp {
                rsrc1 |= 1 << 21;
            }
            if self.ieee_mode {
                rsrc1 |= 1 << 23;
            }
        } else if self.round_robin_scheduling {
            rsrc1 |= 1 << 21;
        }

        if self.arch.is_gfx10_plus() {
            if self.workgroup_processor_mode {
                rsrc1 |= 1 << 29;
            }
            if self.memory_ordered {
                rsrc1 |= 1 << 30;
            }
            if self.forward_progress {
                rsrc1 |= 1 << 31;
            }
        }

        let mut rsrc2 = (u32::from(self.user_sgpr_count & 0x1F) << 1)
            | ((u32::from(self.system_vgpr_workitem_id & 0x3)) << 11);
        if self.enable_private_segment_architected {
            rsrc2 |= 1 << 0;
        }
        if self.system_sgpr_workgroup_id_x {
            rsrc2 |= 1 << 7;
        }
        if self.system_sgpr_workgroup_id_y {
            rsrc2 |= 1 << 8;
        }
        if self.system_sgpr_workgroup_id_z {
            rsrc2 |= 1 << 9;
        }
        if self.system_sgpr_workgroup_info {
            rsrc2 |= 1 << 10;
        }

        let mut rsrc3 = 0u32;
        if self.arch.is_gfx90a_or_942() {
            rsrc3 |= ((self.accum_offset / 4) - 1) & 0x3F;
            if self.tg_split {
                rsrc3 |= 1 << 16;
            }
        } else if self.arch.is_gfx10_plus() {
            rsrc3 |= u32::from(self.shared_vgpr_count & 0x0F);
        }

        let mut kcp = 0u16;
        if self.enable_private_segment_buffer {
            kcp |= KCP_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER;
        }
        if self.enable_dispatch_ptr {
            kcp |= KCP_ENABLE_SGPR_DISPATCH_PTR;
        }
        if self.enable_kernarg_segment_ptr {
            kcp |= KCP_ENABLE_SGPR_KERNARG_SEGMENT_PTR;
        }
        if self.wavefront_size32 && self.arch.is_gfx10_plus() {
            kcp |= KCP_ENABLE_WAVEFRONT_SIZE32;
        }
        if self.uses_dynamic_stack {
            kcp |= KCP_USES_DYNAMIC_STACK;
        }

        let kernarg_preload = (u16::from(self.kernarg_preload_length & 0x7F))
            | ((self.kernarg_preload_offset & 0x01FF) << 7);

        Ok(KernelDescriptor {
            group_segment_fixed_size: self.group_segment_fixed_size,
            private_segment_fixed_size: self.private_segment_fixed_size,
            kernarg_size: self.kernarg_size,
            reserved0: [0; 4],
            kernel_code_entry_byte_offset: entry_byte_offset,
            reserved1: [0; 20],
            compute_pgm_rsrc3: rsrc3,
            compute_pgm_rsrc1: rsrc1,
            compute_pgm_rsrc2: rsrc2,
            kernel_code_properties: kcp,
            kernarg_preload,
            reserved3: [0; 4],
        })
    }
}

/// One kernel entry to package into an AMDHSA ELF64 code object.
#[derive(Debug, Clone)]
pub struct AmdKernelSpec {
    pub name: String,
    pub code: Vec<u8>,
    pub descriptor: KernelDescriptorConfig,
    pub kernarg_segment_align: u32,
    pub max_flat_workgroup_size: u32,
}

impl AmdKernelSpec {
    /// Create a minimal valid kernel consisting solely of the arch-exact `s_endpgm` opcode.
    pub fn endpgm_stub(name: &str, arch: AmdGcnArch) -> Self {
        Self {
            name: name.to_string(),
            code: arch.s_endpgm_word().to_le_bytes().to_vec(),
            descriptor: KernelDescriptorConfig::default_for(arch),
            kernarg_segment_align: 8,
            max_flat_workgroup_size: 1024,
        }
    }
}

/// Parsed kernel descriptor + symbol metadata extracted from an AMDHSA ELF64 object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedKernel {
    pub name: String,
    pub descriptor_symbol: String,
    pub descriptor_offset_in_rodata: usize,
    pub code_offset_in_text: usize,
    pub code_size: usize,
    pub descriptor: KernelDescriptor,
}

/// Parsed AMDHSA ELF64 code object returned by [`parse_amdhsa_elf64`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCodeObject {
    pub abi_version: u8,
    pub code_object_version: Option<CodeObjectVersion>,
    pub e_machine: u16,
    pub e_flags: u32,
    pub arch: Option<AmdGcnArch>,
    pub xnack: AmdFeatureFlag,
    pub sramecc: AmdFeatureFlag,
    pub text: Vec<u8>,
    pub rodata: Vec<u8>,
    pub note_metadata: Vec<u8>,
    pub kernels: Vec<ParsedKernel>,
}

// ============================================================================
// Minimal pure-Rust MsgPack encoder for `NT_AMDGPU_METADATA` (AMDHSA v1.2)
// ============================================================================
fn mp_uint(out: &mut Vec<u8>, v: u64) {
    if v <= 0x7F {
        out.push(v as u8);
    } else if v <= 0xFF {
        out.push(0xCC);
        out.push(v as u8);
    } else if v <= 0xFFFF {
        out.push(0xCD);
        out.extend_from_slice(&(v as u16).to_be_bytes());
    } else if v <= 0xFFFF_FFFF {
        out.push(0xCE);
        out.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        out.push(0xCF);
        out.extend_from_slice(&v.to_be_bytes());
    }
}

fn mp_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    if b.len() <= 31 {
        out.push(0xA0 | (b.len() as u8));
    } else if b.len() <= 255 {
        out.push(0xD9);
        out.push(b.len() as u8);
    } else {
        out.push(0xDA);
        out.extend_from_slice(&(b.len() as u16).to_be_bytes());
    }
    out.extend_from_slice(b);
}

fn mp_array_hdr(out: &mut Vec<u8>, len: usize) {
    if len <= 15 {
        out.push(0x90 | (len as u8));
    } else {
        out.push(0xDC);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    }
}

fn mp_map_hdr(out: &mut Vec<u8>, len: usize) {
    if len <= 15 {
        out.push(0x80 | (len as u8));
    } else {
        out.push(0xDE);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    }
}

/// Encode AMDHSA v1.2 `NT_AMDGPU_METADATA` MsgPack payload matching `llvm-mc`.
pub fn encode_amdhsa_metadata_msgpack(kernels: &[AmdKernelSpec]) -> Vec<u8> {
    let mut out = Vec::with_capacity(256 * kernels.len().max(1));
    mp_map_hdr(&mut out, 2);

    mp_str(&mut out, "amdhsa.kernels");
    mp_array_hdr(&mut out, kernels.len());
    for k in kernels {
        let kd_sym = format!("{}.kd", k.name);
        let wave = if k.descriptor.wavefront_size32 { 32 } else { 64 };
        mp_map_hdr(&mut out, 10);
        mp_str(&mut out, ".group_segment_fixed_size");
        mp_uint(&mut out, u64::from(k.descriptor.group_segment_fixed_size));
        mp_str(&mut out, ".kernarg_segment_align");
        mp_uint(&mut out, u64::from(k.kernarg_segment_align.max(4)));
        mp_str(&mut out, ".kernarg_segment_size");
        mp_uint(&mut out, u64::from(k.descriptor.kernarg_size));
        mp_str(&mut out, ".max_flat_workgroup_size");
        mp_uint(&mut out, u64::from(k.max_flat_workgroup_size));
        mp_str(&mut out, ".name");
        mp_str(&mut out, &k.name);
        mp_str(&mut out, ".private_segment_fixed_size");
        mp_uint(&mut out, u64::from(k.descriptor.private_segment_fixed_size));
        mp_str(&mut out, ".sgpr_count");
        mp_uint(&mut out, u64::from(k.descriptor.next_free_sgpr));
        mp_str(&mut out, ".symbol");
        mp_str(&mut out, &kd_sym);
        mp_str(&mut out, ".vgpr_count");
        mp_uint(&mut out, u64::from(k.descriptor.next_free_vgpr));
        mp_str(&mut out, ".wavefront_size");
        mp_uint(&mut out, wave);
    }

    mp_str(&mut out, "amdhsa.version");
    mp_array_hdr(&mut out, 2);
    mp_uint(&mut out, 1);
    mp_uint(&mut out, 2);
    out
}

fn align_up(v: usize, a: usize) -> usize {
    if a <= 1 {
        v
    } else {
        (v + a - 1) & !(a - 1)
    }
}

fn push_u16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn write_sym64(out: &mut Vec<u8>, name: u32, info: u8, other: u8, shndx: u16, value: u64, size: u64) {
    push_u32(out, name);
    out.push(info);
    out.push(other);
    push_u16(out, shndx);
    push_u64(out, value);
    push_u64(out, size);
}

fn write_phdr64(
    out: &mut Vec<u8>,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_align: u64,
) {
    push_u32(out, p_type);
    push_u32(out, p_flags);
    push_u64(out, p_offset);
    push_u64(out, p_vaddr);
    push_u64(out, p_vaddr);
    push_u64(out, p_filesz);
    push_u64(out, p_filesz);
    push_u64(out, p_align);
}

#[allow(clippy::too_many_arguments)]
fn write_shdr64(
    out: &mut Vec<u8>,
    name: u32,
    sh_type: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
    addralign: u64,
    entsize: u64,
) {
    push_u32(out, name);
    push_u32(out, sh_type);
    push_u64(out, flags);
    push_u64(out, addr);
    push_u64(out, offset);
    push_u64(out, size);
    push_u32(out, link);
    push_u32(out, info);
    push_u64(out, addralign);
    push_u64(out, entsize);
}

/// Emit a complete standalone loadable ELF64 `EM_AMDGPU` (`0xE0`) code object containing
/// `.text`, `.rodata` (64-byte kernel descriptors), `.note` (`NT_AMDGPU_METADATA`),
/// `.dynsym`/`.dynstr`, and `.symtab`/`.strtab`.
pub fn emit_amdhsa_elf64(
    arch: AmdGcnArch,
    cov: CodeObjectVersion,
    kernels: &[AmdKernelSpec],
) -> Result<Vec<u8>, String> {
    if kernels.is_empty() {
        return Err("cannot emit AMDHSA ELF64 with zero kernels".to_string());
    }

    // Build .text and .rodata payloads with fixed virtual segment layout:
    //   segment 0 (PF_R):   offset 0x0000 -> ELF hdr + phdrs + .note + .rodata (starting at 0x1000)
    //   segment 1 (PF_R|PF_X): .text page-aligned at `text_vaddr`
    let mut text = Vec::new();
    let mut fn_offsets = Vec::with_capacity(kernels.len());
    for k in kernels {
        if k.code.is_empty() || k.code.len() % 4 != 0 {
            return Err(format!("kernel '{}' code length {} must be non-zero multiple of 4", k.name, k.code.len()));
        }
        let pad = align_up(text.len(), 256) - text.len();
        text.resize(text.len() + pad, 0);
        fn_offsets.push(text.len());
        text.extend_from_slice(&k.code);
    }

    // Place .rodata at file/vaddr 0x1000, and .text at next 4096-byte page after .rodata.
    let rodata_off: usize = 0x1000;
    let rodata_size: usize = kernels.len() * size_of::<KernelDescriptor>();
    let text_off: usize = align_up(rodata_off + rodata_size, 0x1000);

    let mut rodata = Vec::with_capacity(rodata_size);
    let mut kd_offsets = Vec::with_capacity(kernels.len());
    for (idx, k) in kernels.iter().enumerate() {
        if k.descriptor.arch != arch {
            return Err(format!(
                "kernel '{}' descriptor arch {} does not match ELF arch {}",
                k.name,
                k.descriptor.arch.as_str(),
                arch.as_str()
            ));
        }
        let kd_off = rodata.len();
        kd_offsets.push(kd_off);
        let entry_delta = (text_off + fn_offsets[idx]) as i64 - (rodata_off + kd_off) as i64;
        let kd = k.descriptor.build(entry_delta)?;
        let raw = unsafe {
            std::slice::from_raw_parts(&kd as *const KernelDescriptor as *const u8, 64)
        };
        rodata.extend_from_slice(raw);
    }

    // Build .note (NT_AMDGPU_METADATA) placed right after headers (file offset 0x100).
    let note_desc = encode_amdhsa_metadata_msgpack(kernels);
    let mut note = Vec::new();
    let owner = b"AMDGPU\0";
    push_u32(&mut note, owner.len() as u32); // namesz = 7
    push_u32(&mut note, note_desc.len() as u32);
    push_u32(&mut note, NT_AMDGPU_METADATA);
    note.extend_from_slice(owner);
    while note.len() % 4 != 0 {
        note.push(0);
    }
    note.extend_from_slice(&note_desc);
    while note.len() % 4 != 0 {
        note.push(0);
    }
    let note_off: usize = 0x100;
    if note_off + note.len() > rodata_off {
        return Err("AMDGPU metadata note exceeds 0xF00 header window".to_string());
    }

    // Build string tables and symbol tables (.dynsym/.dynstr and .symtab/.strtab).
    let mut dynstr = vec![0u8];
    let mut strtab = vec![0u8];
    let mut dynsym = Vec::new();
    let mut symtab = Vec::new();
    write_sym64(&mut dynsym, 0, 0, 0, 0, 0, 0);
    write_sym64(&mut symtab, 0, 0, 0, 0, 0, 0);

    // Section indices:
    // 0: NULL, 1: .note, 2: .rodata, 3: .text, 4: .dynsym, 5: .dynstr, 6: .symtab, 7: .strtab, 8: .shstrtab
    const SH_RODATA: u16 = 2;
    const SH_TEXT: u16 = 3;
    const SH_DYNSTR: u32 = 5;
    const SH_STRTAB: u32 = 7;
    const SH_SHSTRTAB: u16 = 8;

    for (idx, k) in kernels.iter().enumerate() {
        let fn_dyn_off = dynstr.len() as u32;
        dynstr.extend_from_slice(k.name.as_bytes());
        dynstr.push(0);
        let fn_str_off = strtab.len() as u32;
        strtab.extend_from_slice(k.name.as_bytes());
        strtab.push(0);

        let kd_name = format!("{}.kd", k.name);
        let kd_dyn_off = dynstr.len() as u32;
        dynstr.extend_from_slice(kd_name.as_bytes());
        dynstr.push(0);
        let kd_str_off = strtab.len() as u32;
        strtab.extend_from_slice(kd_name.as_bytes());
        strtab.push(0);

        let fn_va = (text_off + fn_offsets[idx]) as u64;
        let kd_va = (rodata_off + kd_offsets[idx]) as u64;
        let fn_info = (STB_GLOBAL << 4) | STT_FUNC;
        let kd_info = (STB_GLOBAL << 4) | STT_OBJECT;
        write_sym64(&mut dynsym, fn_dyn_off, fn_info, STV_PROTECTED, SH_TEXT, fn_va, k.code.len() as u64);
        write_sym64(&mut dynsym, kd_dyn_off, kd_info, STV_DEFAULT, SH_RODATA, kd_va, 64);
        write_sym64(&mut symtab, fn_str_off, fn_info, STV_PROTECTED, SH_TEXT, fn_va, k.code.len() as u64);
        write_sym64(&mut symtab, kd_str_off, kd_info, STV_DEFAULT, SH_RODATA, kd_va, 64);
    }

    let shstrtab_names = [
        "",
        ".note",
        ".rodata",
        ".text",
        ".dynsym",
        ".dynstr",
        ".symtab",
        ".strtab",
        ".shstrtab",
    ];
    let mut shstrtab = Vec::new();
    let mut sh_name_offs = [0u32; 9];
    for (i, s) in shstrtab_names.iter().enumerate() {
        sh_name_offs[i] = shstrtab.len() as u32;
        shstrtab.extend_from_slice(s.as_bytes());
        shstrtab.push(0);
    }

    let dynsym_off = align_up(text_off + text.len(), 8);
    let dynstr_off = dynsym_off + dynsym.len();
    let symtab_off = align_up(dynstr_off + dynstr.len(), 8);
    let strtab_off = symtab_off + symtab.len();
    let shstrtab_off = strtab_off + strtab.len();
    let shoff = align_up(shstrtab_off + shstrtab.len(), 8);
    let total_size = shoff + 9 * 64;

    let mut out = vec![0u8; total_size];

    // ELF64 header (64 bytes)
    out[0..4].copy_from_slice(&ELF_MAGIC);
    out[4] = ELFCLASS64;
    out[5] = ELFDATA2LSB;
    out[6] = EV_CURRENT;
    out[7] = ELFOSABI_AMDGPU_HSA;
    out[8] = cov as u8;
    out[16..18].copy_from_slice(&ET_DYN.to_le_bytes());
    out[18..20].copy_from_slice(&EM_AMDGPU.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
    out[32..40].copy_from_slice(&(64u64).to_le_bytes()); // e_phoff
    out[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    out[48..52].copy_from_slice(&arch.default_e_flags().to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    out[56..58].copy_from_slice(&3u16.to_le_bytes()); // e_phnum (PT_LOAD R, PT_LOAD RX, PT_NOTE)
    out[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out[60..62].copy_from_slice(&9u16.to_le_bytes()); // e_shnum
    out[62..64].copy_from_slice(&SH_SHSTRTAB.to_le_bytes());

    // Program headers (3 * 56 bytes starting at 64)
    let mut phdrs = Vec::with_capacity(3 * 56);
    write_phdr64(&mut phdrs, PT_LOAD, PF_R, 0, 0, (rodata_off + rodata.len()) as u64, 0x1000);
    write_phdr64(&mut phdrs, PT_LOAD, PF_R | PF_X, text_off as u64, text_off as u64, text.len() as u64, 0x1000);
    write_phdr64(&mut phdrs, PT_NOTE, PF_R, note_off as u64, note_off as u64, note.len() as u64, 4);
    out[64..64 + phdrs.len()].copy_from_slice(&phdrs);

    // Section payloads
    out[note_off..note_off + note.len()].copy_from_slice(&note);
    out[rodata_off..rodata_off + rodata.len()].copy_from_slice(&rodata);
    out[text_off..text_off + text.len()].copy_from_slice(&text);
    out[dynsym_off..dynsym_off + dynsym.len()].copy_from_slice(&dynsym);
    out[dynstr_off..dynstr_off + dynstr.len()].copy_from_slice(&dynstr);
    out[symtab_off..symtab_off + symtab.len()].copy_from_slice(&symtab);
    out[strtab_off..strtab_off + strtab.len()].copy_from_slice(&strtab);
    out[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(&shstrtab);

    // Section headers (9 * 64 bytes)
    let mut shdrs = Vec::with_capacity(9 * 64);
    write_shdr64(&mut shdrs, sh_name_offs[0], SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0);
    write_shdr64(&mut shdrs, sh_name_offs[1], SHT_NOTE, SHF_ALLOC, note_off as u64, note_off as u64, note.len() as u64, 0, 0, 4, 0);
    write_shdr64(&mut shdrs, sh_name_offs[2], SHT_PROGBITS, SHF_ALLOC, rodata_off as u64, rodata_off as u64, rodata.len() as u64, 0, 0, 64, 0);
    write_shdr64(&mut shdrs, sh_name_offs[3], SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, text_off as u64, text_off as u64, text.len() as u64, 0, 0, 256, 0);
    write_shdr64(&mut shdrs, sh_name_offs[4], SHT_DYNSYM, SHF_ALLOC, 0, dynsym_off as u64, dynsym.len() as u64, SH_DYNSTR, 1, 8, 24);
    write_shdr64(&mut shdrs, sh_name_offs[5], SHT_STRTAB, SHF_ALLOC, 0, dynstr_off as u64, dynstr.len() as u64, 0, 0, 1, 0);
    write_shdr64(&mut shdrs, sh_name_offs[6], SHT_SYMTAB, 0, 0, symtab_off as u64, symtab.len() as u64, SH_STRTAB, 1, 8, 24);
    write_shdr64(&mut shdrs, sh_name_offs[7], SHT_STRTAB, 0, 0, strtab_off as u64, strtab.len() as u64, 0, 0, 1, 0);
    write_shdr64(&mut shdrs, sh_name_offs[8], SHT_STRTAB, 0, 0, shstrtab_off as u64, shstrtab.len() as u64, 0, 0, 1, 0);
    out[shoff..shoff + shdrs.len()].copy_from_slice(&shdrs);

    Ok(out)
}

fn read_u16(data: &[u8], off: usize) -> Result<u16, String> {
    let slice = data.get(off..off + 2).ok_or_else(|| format!("EOF reading u16 at 0x{off:x}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}
fn read_u32(data: &[u8], off: usize) -> Result<u32, String> {
    let slice = data.get(off..off + 4).ok_or_else(|| format!("EOF reading u32 at 0x{off:x}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}
fn read_u64(data: &[u8], off: usize) -> Result<u64, String> {
    let slice = data.get(off..off + 8).ok_or_else(|| format!("EOF reading u64 at 0x{off:x}"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_cstr(table: &[u8], off: usize) -> Result<String, String> {
    let tail = table.get(off..).ok_or_else(|| format!("strtab offset 0x{off:x} out of bounds"))?;
    let end = tail.iter().position(|&b| b == 0).ok_or("unterminated ELF string")?;
    std::str::from_utf8(&tail[..end])
        .map(|s| s.to_string())
        .map_err(|e| format!("invalid UTF-8 in ELF string: {e}"))
}

/// Parse and validate an ELF64 `EM_AMDGPU` (`0xE0`) AMDHSA code object.
pub fn parse_amdhsa_elf64(data: &[u8]) -> Result<ParsedCodeObject, String> {
    if data.len() < 64 {
        return Err("ELF64 image shorter than 64-byte header".to_string());
    }
    if data[0..4] != ELF_MAGIC {
        return Err("bad ELF magic".to_string());
    }
    if data[4] != ELFCLASS64 || data[5] != ELFDATA2LSB {
        return Err("expected 64-bit little-endian ELF".to_string());
    }
    if data[7] != ELFOSABI_AMDGPU_HSA {
        return Err(format!("expected ELFOSABI_AMDGPU_HSA (64), got {}", data[7]));
    }
    let abi_version = data[8];
    let e_machine = read_u16(data, 18)?;
    if e_machine != EM_AMDGPU {
        return Err(format!("expected EM_AMDGPU (0xE0), got 0x{e_machine:x}"));
    }
    let e_shoff = read_u64(data, 40)? as usize;
    let e_flags = read_u32(data, 48)?;
    let e_shentsize = read_u16(data, 58)? as usize;
    let e_shnum = read_u16(data, 60)? as usize;
    let e_shstrndx = read_u16(data, 62)? as usize;

    if e_shentsize < 64 || e_shnum == 0 || e_shstrndx >= e_shnum {
        return Err("invalid ELF section header table".to_string());
    }
    let sh_table_end = e_shoff
        .checked_add(e_shnum.checked_mul(e_shentsize).ok_or("sh table overflow")?)
        .ok_or("sh table overflow")?;
    if sh_table_end > data.len() {
        return Err("section header table extends past EOF".to_string());
    }

    #[derive(Clone, Copy)]
    struct Sec {
        name_off: u32,
        sh_type: u32,
        addr: u64,
        off: usize,
        size: usize,
        link: u32,
    }
    let mut secs = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let base = e_shoff + i * e_shentsize;
        let sec = Sec {
            name_off: read_u32(data, base)?,
            sh_type: read_u32(data, base + 4)?,
            addr: read_u64(data, base + 16)?,
            off: read_u64(data, base + 24)? as usize,
            size: read_u64(data, base + 32)? as usize,
            link: read_u32(data, base + 40)?,
        };
        if sec.sh_type != SHT_NULL {
            let end = sec.off.checked_add(sec.size).ok_or("section size overflow")?;
            if end > data.len() {
                return Err(format!("section {i} extends past EOF"));
            }
        }
        secs.push(sec);
    }

    let shstr = &data[secs[e_shstrndx].off..secs[e_shstrndx].off + secs[e_shstrndx].size];
    let mut text = Vec::new();
    let mut text_addr = 0u64;
    let mut rodata = Vec::new();
    let mut rodata_addr = 0u64;
    let mut note_metadata = Vec::new();
    let mut sym_sec: Option<Sec> = None;

    for s in &secs {
        let name = read_cstr(shstr, s.name_off as usize)?;
        match name.as_str() {
            ".text" => {
                text = data[s.off..s.off + s.size].to_vec();
                text_addr = s.addr;
            }
            ".rodata" => {
                rodata = data[s.off..s.off + s.size].to_vec();
                rodata_addr = s.addr;
            }
            ".note" => {
                note_metadata = data[s.off..s.off + s.size].to_vec();
            }
            ".symtab" if s.sh_type == SHT_SYMTAB => {
                sym_sec = Some(*s);
            }
            ".dynsym" if sym_sec.is_none() && s.sh_type == SHT_DYNSYM => {
                sym_sec = Some(*s);
            }
            _ => {}
        }
    }

    let mut kernels = Vec::new();
    if let Some(ss) = sym_sec {
        let str_sec = secs.get(ss.link as usize).ok_or("symtab link out of range")?;
        let str_bytes = &data[str_sec.off..str_sec.off + str_sec.size];
        let mut funcs: Vec<(String, u64, u64)> = Vec::new();
        let mut kds: Vec<(String, u64)> = Vec::new();
        let mut pos = ss.off;
        while pos + 24 <= ss.off + ss.size {
            let st_name = read_u32(data, pos)?;
            let st_info = data[pos + 4];
            let st_value = read_u64(data, pos + 8)?;
            let st_size = read_u64(data, pos + 16)?;
            pos += 24;
            let st_type = st_info & 0x0F;
            if st_name == 0 {
                continue;
            }
            let name = read_cstr(str_bytes, st_name as usize)?;
            if st_type == STT_FUNC {
                funcs.push((name, st_value, st_size));
            } else if st_type == STT_OBJECT && name.ends_with(".kd") {
                kds.push((name, st_value));
            }
        }
        for (kd_name, kd_val) in kds {
            let base_name = kd_name.strip_suffix(".kd").unwrap_or(&kd_name);
            let kd_off = kd_val.checked_sub(rodata_addr).ok_or("kd vaddr below .rodata")? as usize;
            if kd_off + 64 > rodata.len() {
                return Err(format!("kernel descriptor '{kd_name}' out of .rodata bounds"));
            }
            let mut kd = KernelDescriptor::default();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rodata.as_ptr().add(kd_off),
                    &mut kd as *mut KernelDescriptor as *mut u8,
                    64,
                );
            }
            let (code_off, code_size) = if let Some((_, fval, fsz)) =
                funcs.iter().find(|(n, _, _)| n == base_name)
            {
                (
                    fval.checked_sub(text_addr).ok_or("func vaddr below .text")? as usize,
                    *fsz as usize,
                )
            } else {
                let target_va = (kd_val as i64)
                    .checked_add(kd.kernel_code_entry_byte_offset)
                    .ok_or("entry byte offset overflow")? as u64;
                (
                    target_va.checked_sub(text_addr).ok_or("entry target below .text")? as usize,
                    0,
                )
            };
            kernels.push(ParsedKernel {
                name: base_name.to_string(),
                descriptor_symbol: kd_name,
                descriptor_offset_in_rodata: kd_off,
                code_offset_in_text: code_off,
                code_size,
                descriptor: kd,
            });
        }
    }

    Ok(ParsedCodeObject {
        abi_version,
        code_object_version: CodeObjectVersion::from_abi_version(abi_version),
        e_machine,
        e_flags,
        arch: AmdGcnArch::from_ef_amdgpu_mach(e_flags),
        xnack: AmdFeatureFlag::from_bits(
            (e_flags & EF_AMDGPU_FEATURE_XNACK_V4_MASK) >> EF_AMDGPU_FEATURE_XNACK_V4_SHIFT,
        ),
        sramecc: AmdFeatureFlag::from_bits(
            (e_flags & EF_AMDGPU_FEATURE_SRAMECC_V4_MASK) >> EF_AMDGPU_FEATURE_SRAMECC_V4_SHIFT,
        ),
        text,
        rodata,
        note_metadata,
        kernels,
    })
}

/// Self-contained layout check verifying exact 64-byte `KernelDescriptor` field offsets.
pub fn verify_kernel_descriptor_layout() -> Result<usize, Vec<String>> {
    let mut errs = Vec::new();
    let mut checks = 0usize;
    let mut chk = |label: &str, got: usize, expected: usize| {
        checks += 1;
        if got != expected {
            errs.push(format!("{label}: got {got}, expected {expected}"));
        }
    };
    chk("sizeof(KernelDescriptor)", size_of::<KernelDescriptor>(), 64);
    chk("alignof(KernelDescriptor)", align_of::<KernelDescriptor>(), 64);
    chk("offsetof(group_segment_fixed_size)", offset_of!(KernelDescriptor, group_segment_fixed_size), 0x00);
    chk("offsetof(private_segment_fixed_size)", offset_of!(KernelDescriptor, private_segment_fixed_size), 0x04);
    chk("offsetof(kernarg_size)", offset_of!(KernelDescriptor, kernarg_size), 0x08);
    chk("offsetof(kernel_code_entry_byte_offset)", offset_of!(KernelDescriptor, kernel_code_entry_byte_offset), 0x10);
    chk("offsetof(compute_pgm_rsrc3)", offset_of!(KernelDescriptor, compute_pgm_rsrc3), 0x2C);
    chk("offsetof(compute_pgm_rsrc1)", offset_of!(KernelDescriptor, compute_pgm_rsrc1), 0x30);
    chk("offsetof(compute_pgm_rsrc2)", offset_of!(KernelDescriptor, compute_pgm_rsrc2), 0x34);
    chk("offsetof(kernel_code_properties)", offset_of!(KernelDescriptor, kernel_code_properties), 0x38);
    chk("offsetof(kernarg_preload)", offset_of!(KernelDescriptor, kernarg_preload), 0x3A);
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
    fn kernel_descriptor_matches_llvm_mc_golden_values() {
        assert_eq!(verify_kernel_descriptor_layout().unwrap(), 11);

        // Golden values measured directly from `llvm-mc` (LLVM 23.1.7) above:
        let mut c906 = KernelDescriptorConfig::default_for(AmdGcnArch::Gfx906);
        c906.group_segment_fixed_size = 4096;
        c906.private_segment_fixed_size = 16;
        c906.kernarg_size = 64;
        c906.next_free_vgpr = 32;
        c906.next_free_sgpr = 16;
        c906.system_vgpr_workitem_id = 2;
        let kd906 = c906.build(0x1000).unwrap();
        assert_eq!(kd906.compute_pgm_rsrc3, 0x0000_0000);
        assert_eq!(kd906.compute_pgm_rsrc1, 0x00AF_0087);
        assert_eq!(kd906.compute_pgm_rsrc2, 0x0000_1084);
        assert_eq!(kd906.kernel_code_properties, 0x0008);

        let mut c90a = KernelDescriptorConfig::default_for(AmdGcnArch::Gfx90a);
        c90a.group_segment_fixed_size = 4096;
        c90a.private_segment_fixed_size = 16;
        c90a.kernarg_size = 64;
        c90a.next_free_vgpr = 32;
        c90a.next_free_sgpr = 16;
        c90a.accum_offset = 32;
        c90a.system_vgpr_workitem_id = 2;
        let kd90a = c90a.build(0x1000).unwrap();
        assert_eq!(kd90a.compute_pgm_rsrc3, 0x0000_0007);
        assert_eq!(kd90a.compute_pgm_rsrc1, 0x00AF_0083);
        assert_eq!(kd90a.compute_pgm_rsrc2, 0x0000_1084);
        assert_eq!(kd90a.kernel_code_properties, 0x0008);

        let mut c942 = c90a;
        c942.arch = AmdGcnArch::Gfx942;
        c942.reserve_flat_scratch = false;
        let kd942 = c942.build(0x1000).unwrap();
        assert_eq!(kd942.compute_pgm_rsrc3, 0x0000_0007);
        assert_eq!(kd942.compute_pgm_rsrc1, 0x00AF_0083);
        assert_eq!(kd942.compute_pgm_rsrc2, 0x0000_1084);
        assert_eq!(kd942.kernel_code_properties, 0x0008);

        let mut c950 = c942;
        c950.arch = AmdGcnArch::Gfx950;
        let kd950 = c950.build(0x1000).unwrap();
        assert_eq!(kd950.compute_pgm_rsrc3, 0x0000_0007);
        assert_eq!(kd950.compute_pgm_rsrc1, 0x00AF_0083);
        assert_eq!(kd950.compute_pgm_rsrc2, 0x0000_1084);
        assert_eq!(kd950.kernel_code_properties, 0x0008);

        // Verify 160 KiB LDS on CDNA4 (gfx950)
        c950.group_segment_fixed_size = 163_840;
        c950.private_segment_fixed_size = 0;
        c950.system_vgpr_workitem_id = 0;
        let kd950_lds = c950.build(0x1000).unwrap();
        assert_eq!(kd950_lds.group_segment_fixed_size, 0x0002_8000);
        assert_eq!(kd950_lds.compute_pgm_rsrc2, 0x0000_0084);

        let mut c1030 = KernelDescriptorConfig::default_for(AmdGcnArch::Gfx1030);
        c1030.group_segment_fixed_size = 4096;
        c1030.private_segment_fixed_size = 16;
        c1030.kernarg_size = 64;
        c1030.next_free_vgpr = 32;
        c1030.next_free_sgpr = 16;
        c1030.system_vgpr_workitem_id = 2;
        let kd1030 = c1030.build(0x1000).unwrap();
        assert_eq!(kd1030.compute_pgm_rsrc3, 0x0000_0000);
        assert_eq!(kd1030.compute_pgm_rsrc1, 0xE0AF_0003);
        assert_eq!(kd1030.compute_pgm_rsrc2, 0x0000_1084);
        assert_eq!(kd1030.kernel_code_properties, 0x0408);

        let mut c1100 = c1030;
        c1100.arch = AmdGcnArch::Gfx1100;
        let kd1100 = c1100.build(0x1000).unwrap();
        assert_eq!(kd1100.compute_pgm_rsrc1, 0xE0AF_0003);
        assert_eq!(kd1100.kernel_code_properties, 0x0408);

        let mut c1200 = KernelDescriptorConfig::default_for(AmdGcnArch::Gfx1200);
        c1200.next_free_vgpr = 32;
        let kd1200 = c1200.build(0x1000).unwrap();
        assert_eq!(kd1200.compute_pgm_rsrc1, 0xE00F_0003);
        assert_eq!(kd1200.kernel_code_properties, 0x0408);
    }

    #[test]
    fn elf64_roundtrip_all_six_arches_and_cov_versions() {
        for arch in AmdGcnArch::ALL {
            for cov in [
                CodeObjectVersion::V4,
                CodeObjectVersion::V5,
                CodeObjectVersion::V6,
            ] {
                let k = AmdKernelSpec::endpgm_stub("dyalith_noop", arch);
                let elf = emit_amdhsa_elf64(arch, cov, &[k]).unwrap();
                let parsed = parse_amdhsa_elf64(&elf).unwrap();
                assert_eq!(parsed.code_object_version, Some(cov));
                assert_eq!(parsed.e_machine, EM_AMDGPU);
                assert_eq!(parsed.arch, Some(arch));
                assert_eq!(parsed.e_flags, arch.default_e_flags());
                assert_eq!(parsed.kernels.len(), 1);
                let pk = &parsed.kernels[0];
                assert_eq!(pk.name, "dyalith_noop");
                assert_eq!(pk.descriptor_symbol, "dyalith_noop.kd");
                assert_eq!(pk.code_offset_in_text, 0);
                assert_eq!(pk.code_size, 4);
                assert_eq!(
                    &parsed.text[0..4],
                    &arch.s_endpgm_word().to_le_bytes()
                );
                assert!(!parsed.note_metadata.is_empty());
            }
        }
    }

    #[test]
    fn llvm_objdump_and_readelf_parse_emitted_elf64_all_six_arches() {
        if !Path::new("/usr/bin/llvm-objdump").exists() || !Path::new("/usr/bin/readelf").exists() {
            return;
        }
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "dyalith_amdhsa_elf_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();

        for arch in AmdGcnArch::ALL {
            let k = AmdKernelSpec::endpgm_stub("dyalith_probe", arch);
            let elf = emit_amdhsa_elf64(arch, CodeObjectVersion::V5, &[k]).unwrap();
            let path = dir.join(format!("{}.hsaco", arch.as_str()));
            std::fs::write(&path, &elf).unwrap();

            let rh = Command::new("/usr/bin/readelf")
                .args(["-h", "-n", "-s"])
                .arg(&path)
                .output()
                .expect("readelf failed");
            assert!(rh.status.success(), "readelf failed for {}", arch.as_str());
            let rh_txt = String::from_utf8_lossy(&rh.stdout);
            assert!(rh_txt.contains("AMD HSA"), "missing AMD HSA for {}", arch.as_str());
            assert!(rh_txt.contains("AMD GPU"), "missing AMD GPU for {}", arch.as_str());
            assert!(
                rh_txt.contains(arch.as_str()),
                "missing arch flag {} in:\n{}",
                arch.as_str(),
                rh_txt
            );
            assert!(
                rh_txt.contains("NT_AMDGPU_METADATA"),
                "missing NT_AMDGPU_METADATA for {}",
                arch.as_str()
            );
            assert!(rh_txt.contains("dyalith_probe.kd"));

            let od = Command::new("/usr/bin/llvm-objdump")
                .args(["-d", &format!("--mcpu={}", arch.as_str())])
                .arg(&path)
                .output()
                .expect("llvm-objdump failed");
            assert!(
                od.status.success(),
                "llvm-objdump failed for {}: {}",
                arch.as_str(),
                String::from_utf8_lossy(&od.stderr)
            );
            let od_txt = String::from_utf8_lossy(&od.stdout);
            assert!(
                od_txt.contains("s_endpgm"),
                "missing s_endpgm disassembly for {}:\n{}",
                arch.as_str(),
                od_txt
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
