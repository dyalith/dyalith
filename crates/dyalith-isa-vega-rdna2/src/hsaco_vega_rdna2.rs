//! Self-contained ELF64 `EM_AMDGPU` (`0xE0`) AMDHSA V3 code-object (`.hsaco`) emitter & parser
//! for Vega 20 (`gfx906`, Wave64) and RDNA 2 (`gfx1030`, Wave32).
//!
//! Layout follows the HSA / AMDHSA Code Object V3 specification:
//! - `EI_CLASS = 2` (ELF64), `EI_DATA = 1` (little-endian), `EI_OSABI = 0x40` (`ELFOSABI_AMDGPU_HSA`),
//!   `EI_ABIVERSION = 1` (V3).
//! - `e_type = ET_DYN (3)`, `e_machine = EM_AMDGPU (0xE0)`.
//! - `e_flags = EF_AMDGPU_MACH_AMDGCN_GFX906 (0x2F)` or `EF_AMDGPU_MACH_AMDGCN_GFX1030 (0x36)`.
//! - `.rodata`: 64-byte `amdhsa::kernel_descriptor_t` (`<name>.kd`) per kernel, with exact
//!   `kernel_code_entry_byte_offset`, `COMPUTE_PGM_RSRC1/2`, and `WAVEFRONT_SIZE32` bit.
//! - `.text`: 256-byte-aligned machine code per kernel.
//! - `.note`: `NT_AMDGPU_METADATA (32)` (`"AMDGPU\0"`) MsgPack metadata (`amdhsa.version = [1, 0]`).
//! - Program headers: `PT_LOAD (PF_R)` for `.rodata`/`.dynsym`/`.dynstr`, `PT_LOAD (PF_R|PF_X)` for
//!   `.text`, and `PT_NOTE` for `.note`.
//!
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero `unsafe`.

use crate::arch_vega_rdna2::{
    AmdTarget, EF_AMDGPU_MACH_AMDGCN_GFX1030, EF_AMDGPU_MACH_AMDGCN_GFX906, EF_AMDGPU_MACH_MASK,
    ELFABIVERSION_AMDGPU_HSA_V3, ELFOSABI_AMDGPU_HSA, EM_AMDGPU, GeneratedKernelAmd,
};

const EI_CLASS: usize = 4;
const EI_DATA: usize = 5;
const EI_VERSION: usize = 6;
const EI_OSABI: usize = 7;
const EI_ABIVERSION: usize = 8;

const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT: u8 = 1;
const ET_DYN: u16 = 3;

const PT_LOAD: u32 = 1;
const PT_NOTE: u32 = 4;
const PF_X: u32 = 1;
const PF_R: u32 = 4;

const SHT_PROGBITS: u32 = 1;
const SHT_STRTAB: u32 = 3;
const SHT_NOTE: u32 = 7;
const SHT_DYNSYM: u32 = 11;

const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

const NT_AMDGPU_METADATA: u32 = 32;

const STB_GLOBAL: u8 = 1;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STV_PROTECTED: u8 = 3;

/// Kernel descriptor size in bytes (`amdhsa::kernel_descriptor_t`).
pub const AMDHSA_KD_SIZE: usize = 64;

/// Parsed summary of a single kernel inside an emitted/loaded `.hsaco` code object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHsacoKernel {
    pub name: String,
    pub code: Vec<u8>,
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    pub compute_pgm_rsrc1: u32,
    pub compute_pgm_rsrc2: u32,
    pub kernel_code_properties: u16,
    pub wavefront_size32: bool,
    pub kd_offset: u64,
    pub entry_offset: u64,
}

/// Parsed AMDHSA V3 ELF64 code object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHsaco {
    pub target: AmdTarget,
    pub abi_version: u8,
    pub e_flags: u32,
    pub metadata_msgpack: Vec<u8>,
    pub kernels: Vec<ParsedHsacoKernel>,
}

#[inline]
fn align_up(val: usize, align: usize) -> usize {
    if align <= 1 {
        val
    } else {
        (val + align - 1) & !(align - 1)
    }
}

/// Minimal pure-Rust MsgPack encoder used for `NT_AMDGPU_METADATA` (Code Object V3).
struct MsgPack(Vec<u8>);

impl MsgPack {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn fixmap(&mut self, len: usize) {
        if len <= 15 {
            self.0.push(0x80 | (len as u8));
        } else {
            self.0.push(0xDE);
            self.0.extend_from_slice(&(len as u16).to_be_bytes());
        }
    }
    fn fixarray(&mut self, len: usize) {
        if len <= 15 {
            self.0.push(0x90 | (len as u8));
        } else {
            self.0.push(0xDC);
            self.0.extend_from_slice(&(len as u16).to_be_bytes());
        }
    }
    fn str(&mut self, s: &str) {
        let b = s.as_bytes();
        if b.len() <= 31 {
            self.0.push(0xA0 | (b.len() as u8));
        } else if b.len() <= 255 {
            self.0.push(0xD9);
            self.0.push(b.len() as u8);
        } else {
            self.0.push(0xDA);
            self.0.extend_from_slice(&(b.len() as u16).to_be_bytes());
        }
        self.0.extend_from_slice(b);
    }
    fn uint(&mut self, v: u32) {
        if v <= 0x7F {
            self.0.push(v as u8);
        } else if v <= 0xFF {
            self.0.push(0xCC);
            self.0.push(v as u8);
        } else if v <= 0xFFFF {
            self.0.push(0xCD);
            self.0.extend_from_slice(&(v as u16).to_be_bytes());
        } else {
            self.0.push(0xCE);
            self.0.extend_from_slice(&v.to_be_bytes());
        }
    }
}

fn build_amdhsa_metadata_note(kernels: &[&GeneratedKernelAmd]) -> Vec<u8> {
    let mut mp = MsgPack::new();
    mp.fixmap(2);
    mp.str("amdhsa.version");
    mp.fixarray(2);
    mp.uint(1);
    mp.uint(0);

    mp.str("amdhsa.kernels");
    mp.fixarray(kernels.len());
    for k in kernels {
        let kd_sym = format!("{}.kd", k.name);
        let max_flat_wg = k.workgroup_size[0] * k.workgroup_size[1] * k.workgroup_size[2];
        mp.fixmap(10);
        mp.str(".name");
        mp.str(&k.name);
        mp.str(".symbol");
        mp.str(&kd_sym);
        mp.str(".kernarg_segment_size");
        mp.uint(k.kernarg_bytes);
        mp.str(".group_segment_fixed_size");
        mp.uint(k.lds_bytes);
        mp.str(".private_segment_fixed_size");
        mp.uint(k.private_bytes);
        mp.str(".kernarg_segment_align");
        mp.uint(8);
        mp.str(".wavefront_size");
        mp.uint(k.target.caps().wavefront_size);
        mp.str(".sgpr_count");
        mp.uint(k.sgpr_count);
        mp.str(".vgpr_count");
        mp.uint(k.vgpr_count);
        mp.str(".max_flat_workgroup_size");
        mp.uint(max_flat_wg);
    }

    // Wrap in ELF note header: namesz(4) + descsz(4) + type(4) + "AMDGPU\0\0"(8) + desc(aligned 4)
    let name = b"AMDGPU\0";
    let mut note = Vec::with_capacity(24 + mp.0.len());
    note.extend_from_slice(&(name.len() as u32).to_le_bytes());
    note.extend_from_slice(&(mp.0.len() as u32).to_le_bytes());
    note.extend_from_slice(&NT_AMDGPU_METADATA.to_le_bytes());
    note.extend_from_slice(name);
    note.push(0); // pad "AMDGPU\0" (7 B) to 8 B
    note.extend_from_slice(&mp.0);
    while note.len() % 4 != 0 {
        note.push(0);
    }
    note
}

struct StrTab(Vec<u8>);

impl StrTab {
    fn new() -> Self {
        Self(vec![0u8])
    }
    fn add(&mut self, s: &str) -> u32 {
        let off = self.0.len() as u32;
        self.0.extend_from_slice(s.as_bytes());
        self.0.push(0);
        off
    }
}

fn write_phdr(
    out: &mut Vec<u8>,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_align: u64,
) {
    out.extend_from_slice(&p_type.to_le_bytes());
    out.extend_from_slice(&p_flags.to_le_bytes());
    out.extend_from_slice(&p_offset.to_le_bytes());
    out.extend_from_slice(&p_vaddr.to_le_bytes());
    out.extend_from_slice(&p_vaddr.to_le_bytes()); // p_paddr
    out.extend_from_slice(&p_filesz.to_le_bytes());
    out.extend_from_slice(&p_filesz.to_le_bytes()); // p_memsz
    out.extend_from_slice(&p_align.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn write_shdr(
    out: &mut Vec<u8>,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
) {
    out.extend_from_slice(&sh_name.to_le_bytes());
    out.extend_from_slice(&sh_type.to_le_bytes());
    out.extend_from_slice(&sh_flags.to_le_bytes());
    out.extend_from_slice(&sh_addr.to_le_bytes());
    out.extend_from_slice(&sh_offset.to_le_bytes());
    out.extend_from_slice(&sh_size.to_le_bytes());
    out.extend_from_slice(&sh_link.to_le_bytes());
    out.extend_from_slice(&sh_info.to_le_bytes());
    out.extend_from_slice(&sh_addralign.to_le_bytes());
    out.extend_from_slice(&sh_entsize.to_le_bytes());
}

fn write_sym64(
    out: &mut Vec<u8>,
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
) {
    out.extend_from_slice(&st_name.to_le_bytes());
    out.push(st_info);
    out.push(st_other);
    out.extend_from_slice(&st_shndx.to_le_bytes());
    out.extend_from_slice(&st_value.to_le_bytes());
    out.extend_from_slice(&st_size.to_le_bytes());
}

/// Emit a complete, page-aligned AMDHSA V3 ELF64 `.hsaco` shared code object containing one or more
/// kernels targeting the same [`AmdTarget`] (`gfx906` or `gfx1030`).
pub fn emit_hsaco_v3(target: AmdTarget, kernels: &[&GeneratedKernelAmd]) -> Result<Vec<u8>, String> {
    if kernels.is_empty() {
        return Err("cannot emit empty AMDHSA V3 code object".to_string());
    }
    for k in kernels {
        if k.target != target {
            return Err(format!(
                "kernel {} targets {} but code object target is {}",
                k.name,
                k.target.arch_tag(),
                target.arch_tag()
            ));
        }
        if k.code.is_empty() || k.code.len() % 4 != 0 {
            return Err(format!(
                "kernel {} code size {} is not a non-zero multiple of 4 bytes",
                k.name,
                k.code.len()
            ));
        }
    }

    // Build section names & dynstr
    let mut shstr = StrTab::new();
    let sn_rodata = shstr.add(".rodata");
    let sn_text = shstr.add(".text");
    let sn_dynsym = shstr.add(".dynsym");
    let sn_dynstr = shstr.add(".dynstr");
    let sn_note = shstr.add(".note");
    let sn_shstrtab = shstr.add(".shstrtab");

    let mut dynstr = StrTab::new();
    let mut sym_name_offs = Vec::with_capacity(kernels.len());
    for k in kernels {
        let fn_off = dynstr.add(&k.name);
        let kd_off = dynstr.add(&format!("{}.kd", k.name));
        sym_name_offs.push((fn_off, kd_off));
    }

    let note_bytes = build_amdhsa_metadata_note(kernels);

    // File layout:
    //   0x0000: ELF64 header (64 B) + 3 Phdrs (3 * 56 = 168 B) = 232 B
    //   0x0100: .rodata (64 B * N descriptors) — Segment 0 (PT_LOAD PF_R)
    //   ..    : .dynsym (24 B * (1 + 2*N))
    //   ..    : .dynstr
    //   0x1000: .text (each kernel 256 B aligned) — Segment 1 (PT_LOAD PF_R|PF_X)
    //   ..    : .note (PT_NOTE, aligned to 4)
    //   ..    : .shstrtab
    //   ..    : Section headers (7 * 64 B)
    let rodata_off = 0x100usize;
    let rodata_size = kernels.len() * AMDHSA_KD_SIZE;

    let dynsym_off = align_up(rodata_off + rodata_size, 8);
    let dynsym_count = 1 + kernels.len() * 2;
    let dynsym_size = dynsym_count * 24;

    let dynstr_off = dynsym_off + dynsym_size;
    let dynstr_size = dynstr.0.len();

    let ro_seg_end = dynstr_off + dynstr_size;
    let text_off = align_up(ro_seg_end, 0x1000);

    let mut text_buf = Vec::new();
    let mut kern_text_rel = Vec::with_capacity(kernels.len());
    for k in kernels {
        let pad = align_up(text_buf.len(), 256) - text_buf.len();
        text_buf.resize(text_buf.len() + pad, 0);
        kern_text_rel.push(text_buf.len());
        text_buf.extend_from_slice(&k.code);
    }
    let text_size = text_buf.len();

    let note_off = align_up(text_off + text_size, 4);
    let note_size = note_bytes.len();

    let shstr_off = note_off + note_size;
    let shstr_size = shstr.0.len();

    let shdr_off = align_up(shstr_off + shstr_size, 8);

    // Build .rodata (64-byte amdhsa::kernel_descriptor_t per kernel)
    let mut rodata_buf = Vec::with_capacity(rodata_size);
    let mut kern_kd_offs = Vec::with_capacity(kernels.len());
    let mut kern_entry_offs = Vec::with_capacity(kernels.len());
    for (i, k) in kernels.iter().enumerate() {
        let kd_addr = (rodata_off + i * AMDHSA_KD_SIZE) as u64;
        let entry_addr = (text_off + kern_text_rel[i]) as u64;
        let entry_delta = (entry_addr as i64) - (kd_addr as i64);
        kern_kd_offs.push(kd_addr);
        kern_entry_offs.push(entry_addr);

        let mut kd = [0u8; AMDHSA_KD_SIZE];
        kd[0x00..0x04].copy_from_slice(&k.lds_bytes.to_le_bytes()); // group_segment_fixed_size
        kd[0x04..0x08].copy_from_slice(&k.private_bytes.to_le_bytes()); // private_segment_fixed_size
        kd[0x08..0x0C].copy_from_slice(&k.kernarg_bytes.to_le_bytes()); // kernarg_size
        // 0x0C..0x10 reserved0 = 0
        kd[0x10..0x18].copy_from_slice(&entry_delta.to_le_bytes()); // kernel_code_entry_byte_offset
        // 0x18..0x2C reserved1 = 0
        // 0x2C..0x30 compute_pgm_rsrc3 = 0 (gfx906/gfx1030)
        kd[0x30..0x34].copy_from_slice(&k.compute_pgm_rsrc1().to_le_bytes());
        kd[0x34..0x38].copy_from_slice(&k.compute_pgm_rsrc2().to_le_bytes());
        kd[0x38..0x3A].copy_from_slice(&k.kernel_code_properties().to_le_bytes());
        rodata_buf.extend_from_slice(&kd);
    }

    // Build .dynsym (section indices: 1=.rodata, 2=.text, 3=.dynsym, 4=.dynstr, 5=.note, 6=.shstrtab)
    let mut dynsym_buf = Vec::with_capacity(dynsym_size);
    write_sym64(&mut dynsym_buf, 0, 0, 0, 0, 0, 0); // STN_UNDEF
    for (i, k) in kernels.iter().enumerate() {
        let (fn_name, kd_name) = sym_name_offs[i];
        write_sym64(
            &mut dynsym_buf,
            fn_name,
            (STB_GLOBAL << 4) | STT_FUNC,
            STV_PROTECTED,
            2, // .text
            kern_entry_offs[i],
            k.code.len() as u64,
        );
        write_sym64(
            &mut dynsym_buf,
            kd_name,
            (STB_GLOBAL << 4) | STT_OBJECT,
            0,
            1, // .rodata
            kern_kd_offs[i],
            AMDHSA_KD_SIZE as u64,
        );
    }

    let total_size = shdr_off + 7 * 64;
    let mut out = Vec::with_capacity(total_size);

    // ELF64 header (64 bytes)
    let mut e_ident = [0u8; 16];
    e_ident[0..4].copy_from_slice(b"\x7FELF");
    e_ident[EI_CLASS] = ELFCLASS64;
    e_ident[EI_DATA] = ELFDATA2LSB;
    e_ident[EI_VERSION] = EV_CURRENT;
    e_ident[EI_OSABI] = ELFOSABI_AMDGPU_HSA;
    e_ident[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V3;
    out.extend_from_slice(&e_ident);
    out.extend_from_slice(&ET_DYN.to_le_bytes());
    out.extend_from_slice(&EM_AMDGPU.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // e_version
    out.extend_from_slice(&0u64.to_le_bytes()); // e_entry
    out.extend_from_slice(&64u64.to_le_bytes()); // e_phoff
    out.extend_from_slice(&(shdr_off as u64).to_le_bytes()); // e_shoff
    out.extend_from_slice(&target.elf_mach().to_le_bytes()); // e_flags
    out.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out.extend_from_slice(&56u16.to_le_bytes()); // e_phentsize
    out.extend_from_slice(&3u16.to_le_bytes()); // e_phnum
    out.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&7u16.to_le_bytes()); // e_shnum
    out.extend_from_slice(&6u16.to_le_bytes()); // e_shstrndx

    // Program headers
    write_phdr(&mut out, PT_LOAD, PF_R, 0, 0, ro_seg_end as u64, 0x1000);
    write_phdr(
        &mut out,
        PT_LOAD,
        PF_R | PF_X,
        text_off as u64,
        text_off as u64,
        text_size as u64,
        0x1000,
    );
    write_phdr(
        &mut out,
        PT_NOTE,
        PF_R,
        note_off as u64,
        note_off as u64,
        note_size as u64,
        4,
    );

    // Emit sections with exact padding
    out.resize(rodata_off, 0);
    out.extend_from_slice(&rodata_buf);
    out.resize(dynsym_off, 0);
    out.extend_from_slice(&dynsym_buf);
    out.extend_from_slice(&dynstr.0);
    out.resize(text_off, 0);
    out.extend_from_slice(&text_buf);
    out.resize(note_off, 0);
    out.extend_from_slice(&note_bytes);
    out.extend_from_slice(&shstr.0);
    out.resize(shdr_off, 0);

    // Section headers (7 entries)
    write_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0); // 0: NULL
    write_shdr(
        &mut out,
        sn_rodata,
        SHT_PROGBITS,
        SHF_ALLOC,
        rodata_off as u64,
        rodata_off as u64,
        rodata_size as u64,
        0,
        0,
        64,
        0,
    ); // 1: .rodata
    write_shdr(
        &mut out,
        sn_text,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        text_off as u64,
        text_off as u64,
        text_size as u64,
        0,
        0,
        256,
        0,
    ); // 2: .text
    write_shdr(
        &mut out,
        sn_dynsym,
        SHT_DYNSYM,
        SHF_ALLOC,
        dynsym_off as u64,
        dynsym_off as u64,
        dynsym_size as u64,
        4, // .dynstr
        1, // first non-local symbol
        8,
        24,
    ); // 3: .dynsym
    write_shdr(
        &mut out,
        sn_dynstr,
        SHT_STRTAB,
        SHF_ALLOC,
        dynstr_off as u64,
        dynstr_off as u64,
        dynstr_size as u64,
        0,
        0,
        1,
        0,
    ); // 4: .dynstr
    write_shdr(
        &mut out,
        sn_note,
        SHT_NOTE,
        0,
        0,
        note_off as u64,
        note_size as u64,
        0,
        0,
        4,
        0,
    ); // 5: .note
    write_shdr(
        &mut out,
        sn_shstrtab,
        SHT_STRTAB,
        0,
        0,
        shstr_off as u64,
        shstr_size as u64,
        0,
        0,
        1,
        0,
    ); // 6: .shstrtab

    debug_assert_eq!(out.len(), total_size);
    Ok(out)
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> Result<u16, String> {
    let s = b.get(off..off + 2).ok_or("truncated ELF u16")?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}
#[inline]
fn rd_u32(b: &[u8], off: usize) -> Result<u32, String> {
    let s = b.get(off..off + 4).ok_or("truncated ELF u32")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
#[inline]
fn rd_u64(b: &[u8], off: usize) -> Result<u64, String> {
    let s = b.get(off..off + 8).ok_or("truncated ELF u64")?;
    Ok(u64::from_le_bytes(s.try_into().unwrap()))
}
#[inline]
fn rd_i64(b: &[u8], off: usize) -> Result<i64, String> {
    let s = b.get(off..off + 8).ok_or("truncated ELF i64")?;
    Ok(i64::from_le_bytes(s.try_into().unwrap()))
}

fn read_cstr(tab: &[u8], off: usize) -> Result<String, String> {
    let slice = tab.get(off..).ok_or("string table offset out of bounds")?;
    let end = slice.iter().position(|&c| c == 0).ok_or("unterminated ELF string")?;
    std::str::from_utf8(&slice[..end])
        .map(|s| s.to_string())
        .map_err(|e| format!("invalid UTF-8 in ELF string: {e}"))
}

/// Parse and validate an AMDHSA V3 ELF64 `.hsaco` code object.
pub fn parse_hsaco(bytes: &[u8]) -> Result<ParsedHsaco, String> {
    if bytes.len() < 64 {
        return Err("HSACO too small for ELF64 header".to_string());
    }
    if &bytes[0..4] != b"\x7FELF" {
        return Err("invalid ELF magic".to_string());
    }
    if bytes[EI_CLASS] != ELFCLASS64 || bytes[EI_DATA] != ELFDATA2LSB {
        return Err("expected ELF64 little-endian".to_string());
    }
    if bytes[EI_OSABI] != ELFOSABI_AMDGPU_HSA {
        return Err(format!("expected ELFOSABI_AMDGPU_HSA (0x40), got 0x{:02x}", bytes[EI_OSABI]));
    }
    let abi_version = bytes[EI_ABIVERSION];
    let e_machine = rd_u16(bytes, 18)?;
    if e_machine != EM_AMDGPU {
        return Err(format!("expected EM_AMDGPU (0xE0), got 0x{e_machine:04x}"));
    }
    let e_shoff = rd_u64(bytes, 40)? as usize;
    let e_flags = rd_u32(bytes, 48)?;
    let e_shentsize = rd_u16(bytes, 58)? as usize;
    let e_shnum = rd_u16(bytes, 60)? as usize;
    let e_shstrndx = rd_u16(bytes, 62)? as usize;

    let target = match e_flags & EF_AMDGPU_MACH_MASK {
        EF_AMDGPU_MACH_AMDGCN_GFX906 => AmdTarget::Gfx906,
        EF_AMDGPU_MACH_AMDGCN_GFX1030 => AmdTarget::Gfx1030,
        other => return Err(format!("unsupported AMDGPU ELF mach 0x{other:02x}")),
    };

    if e_shentsize < 64 || e_shstrndx >= e_shnum {
        return Err("invalid ELF section header table".to_string());
    }
    let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = rd_u64(bytes, shstr_hdr + 24)? as usize;
    let shstr_sz = rd_u64(bytes, shstr_hdr + 32)? as usize;
    let shstr = bytes.get(shstr_off..shstr_off + shstr_sz).ok_or("truncated .shstrtab")?;

    let mut dynsym_slice: Option<&[u8]> = None;
    let mut dynstr_slice: Option<&[u8]> = None;
    let mut metadata_msgpack = Vec::new();
    let mut rodata_off_base = 0usize;
    let mut text_off_base = 0usize;

    for i in 0..e_shnum {
        let h = e_shoff + i * e_shentsize;
        let name = read_cstr(shstr, rd_u32(bytes, h)? as usize)?;
        let off = rd_u64(bytes, h + 24)? as usize;
        let sz = rd_u64(bytes, h + 32)? as usize;
        let sec = bytes.get(off..off + sz).ok_or_else(|| format!("truncated section {name}"))?;
        match name.as_str() {
            ".dynsym" => dynsym_slice = Some(sec),
            ".dynstr" => dynstr_slice = Some(sec),
            ".rodata" => rodata_off_base = off,
            ".text" => text_off_base = off,
            ".note" if sec.len() >= 20 => {
                let namesz = rd_u32(sec, 0)? as usize;
                let descsz = rd_u32(sec, 4)? as usize;
                let ntype = rd_u32(sec, 8)?;
                if ntype == NT_AMDGPU_METADATA && namesz == 7 && &sec[12..19] == b"AMDGPU\0" {
                    let desc_start = 12 + align_up(namesz, 4);
                    if let Some(d) = sec.get(desc_start..desc_start + descsz) {
                        metadata_msgpack = d.to_vec();
                    }
                }
            }
            _ => {}
        }
    }

    let dynsym = dynsym_slice.ok_or("missing .dynsym")?;
    let dynstr = dynstr_slice.ok_or("missing .dynstr")?;

    // Collect symbol table entries
    let mut funcs = Vec::new();
    let mut kds = Vec::new();
    for chunk in dynsym.chunks_exact(24).skip(1) {
        let st_name = rd_u32(chunk, 0)? as usize;
        let st_info = chunk[4];
        let st_value = rd_u64(chunk, 8)?;
        let st_size = rd_u64(chunk, 16)?;
        let name = read_cstr(dynstr, st_name)?;
        match st_info & 0x0F {
            STT_FUNC => funcs.push((name, st_value, st_size)),
            STT_OBJECT => kds.push((name, st_value, st_size)),
            _ => {}
        }
    }

    let mut kernels = Vec::with_capacity(funcs.len());
    for (name, fn_val, fn_sz) in funcs {
        let kd_name = format!("{name}.kd");
        let (_, kd_val, kd_sz) = kds
            .iter()
            .find(|(n, _, _)| n == &kd_name)
            .ok_or_else(|| format!("missing kernel descriptor symbol {kd_name}"))?;
        if (*kd_sz as usize) < AMDHSA_KD_SIZE {
            return Err(format!("kernel descriptor {kd_name} too small ({kd_sz} B)"));
        }
        let kd_off = *kd_val as usize;
        if kd_off < rodata_off_base {
            return Err(format!("kernel descriptor {kd_name} offset before .rodata"));
        }
        let kd = bytes.get(kd_off..kd_off + AMDHSA_KD_SIZE).ok_or("truncated kernel descriptor")?;
        let group_segment_fixed_size = rd_u32(kd, 0x00)?;
        let private_segment_fixed_size = rd_u32(kd, 0x04)?;
        let kernarg_size = rd_u32(kd, 0x08)?;
        let entry_delta = rd_i64(kd, 0x10)?;
        let entry_offset = ((*kd_val as i64) + entry_delta) as u64;
        if entry_offset != fn_val {
            return Err(format!(
                "kernel {name} entry delta mismatch: kd+delta=0x{entry_offset:x} != sym=0x{fn_val:x}"
            ));
        }
        if (entry_offset as usize) < text_off_base {
            return Err(format!("kernel {name} entry before .text"));
        }
        let compute_pgm_rsrc1 = rd_u32(kd, 0x30)?;
        let compute_pgm_rsrc2 = rd_u32(kd, 0x34)?;
        let kernel_code_properties = rd_u16(kd, 0x38)?;
        let wavefront_size32 = (kernel_code_properties & (1 << 10)) != 0;
        let code = bytes
            .get(fn_val as usize..(fn_val + fn_sz) as usize)
            .ok_or_else(|| format!("truncated code for {name}"))?
            .to_vec();

        kernels.push(ParsedHsacoKernel {
            name,
            code,
            group_segment_fixed_size,
            private_segment_fixed_size,
            kernarg_size,
            compute_pgm_rsrc1,
            compute_pgm_rsrc2,
            kernel_code_properties,
            wavefront_size32,
            kd_offset: *kd_val,
            entry_offset,
        });
    }

    Ok(ParsedHsaco {
        target,
        abi_version,
        e_flags,
        metadata_msgpack,
        kernels,
    })
}
