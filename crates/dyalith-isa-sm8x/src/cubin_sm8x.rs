//! Pure-Rust NVIDIA Ampere (`sm_80` & `sm_86`) ELF64 `.cubin` Emitter and Validator.
//!
//! Packages raw 128-bit Ampere SASS kernels from [`crate::sass_sm8x`] into a standard
//! NVIDIA CUDA ELF64 `.cubin` verified by CUDA 12.9 `nvdisasm -b SM80` / `-b SM86`:
//! - ELF64 header: `ELFOSABI_CUDA (0x33)`, ABI v7, `ET_EXEC`, `EM_CUDA (190)`, `e_version = 0x81`,
//!   `e_flags = 0x0050_0550` (`EF_CUDA_SM80`) or `0x0056_0556` (`EF_CUDA_SM86`).
//! - Per-kernel `.nv.info.<fn>` (`EIATTR_PARAM_CBANK` starting at **`0x0160`**,
//!   `EIATTR_CBANK_PARAM_SIZE`, `EIATTR_KPARAM_INFO`[], `EIATTR_MAXREG_COUNT`,
//!   `EIATTR_EXIT_INSTR_OFFSETS`, `EIATTR_CRS_STACK_SIZE`).
//! - Per-kernel `.nv.constant0.<fn>` (`0x160 + param_bytes`), `.text.<fn>` (128-byte aligned,
//!   `sh_info = (regs << 24) | sym_idx`, `SHF_BARRIERS`), optional `.nv.shared.<fn>`.
//!
//! Zero external crates, zero runtime CUDA, zero `ptxas`.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

#![allow(dead_code)]

use crate::sass_sm8x::{AmpereTarget, GeneratedKernelSm8x, SM8X_CBUF0_PARAM_BASE};

/// One kernel parameter descriptor for `.nv.info.<func>` (`EIATTR_KPARAM_INFO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CubinParamSm8x {
    /// Byte offset inside the parameter block (relative to `c[0x0][0x160]`).
    pub offset: u16,
    /// Parameter size in bytes (`4` or `8`).
    pub size: u16,
}

/// Complete Ampere kernel specification for `.cubin` packaging.
pub struct CubinKernelSpecSm8x<'a> {
    pub kernel: &'a GeneratedKernelSm8x,
    pub params: &'a [CubinParamSm8x],
}

/// Parsed summary of a single kernel extracted from an Ampere ELF64 `.cubin`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedCubinKernelSm8x {
    pub name: String,
    pub target: AmpereTarget,
    pub code: Vec<u8>,
    pub regs: u32,
    pub barriers: u32,
    pub smem_bytes: u32,
    pub cbuf0_size: u32,
    pub param_cbank_offset: u16,
    pub param_bytes: u16,
}

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        v
    } else {
        (v + align - 1) & !(align - 1)
    }
}

/// Scan 16-byte Ampere SASS instructions for `EXIT` byte offsets (`op12 == 0x94d`).
pub fn find_ampere_exit_offsets(code: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    for (idx, chunk) in code.chunks_exact(16).enumerate() {
        let lo = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        if (lo & 0xFFF) == 0x94d {
            out.push((idx * 16) as u32);
        }
    }
    out
}

struct StrTab {
    buf: Vec<u8>,
}

impl StrTab {
    fn new() -> Self {
        Self { buf: vec![0u8] }
    }
    fn add(&mut self, s: &str) -> u32 {
        let off = self.buf.len() as u32;
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
        off
    }
}

struct SecHdr {
    name_off: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
}

impl SecHdr {
    fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.name_off.to_le_bytes());
        out.extend_from_slice(&self.sh_type.to_le_bytes());
        out.extend_from_slice(&self.sh_flags.to_le_bytes());
        out.extend_from_slice(&self.sh_addr.to_le_bytes());
        out.extend_from_slice(&self.sh_offset.to_le_bytes());
        out.extend_from_slice(&self.sh_size.to_le_bytes());
        out.extend_from_slice(&self.sh_link.to_le_bytes());
        out.extend_from_slice(&self.sh_info.to_le_bytes());
        out.extend_from_slice(&self.sh_addralign.to_le_bytes());
        out.extend_from_slice(&self.sh_entsize.to_le_bytes());
    }
}

/// Emit a complete NVIDIA Ampere (`sm_80` or `sm_86`) ELF64 `.cubin` (`c[0x0][0x160]` ABI).
pub fn emit_sm8x_cubin(target: AmpereTarget, kernels: &[CubinKernelSpecSm8x<'_>]) -> Vec<u8> {
    assert!(!kernels.is_empty(), "cubin must contain at least one kernel");
    for spec in kernels {
        assert_eq!(
            spec.kernel.target, target,
            "kernel `{}` target {:?} mismatches cubin target {:?}",
            spec.kernel.name, spec.kernel.target, target
        );
    }

    let n = kernels.len();
    let idx_shstrtab = 1u32;
    let idx_strtab = 2u32;
    let idx_symtab = 3u32;
    let idx_fn_info_base = 5u32;
    let idx_const0_base = idx_fn_info_base + (n as u32);
    let idx_text_base = idx_const0_base + (n as u32);
    let idx_shared_base = idx_text_base + (n as u32);

    let mut shared_sec_idx: Vec<Option<u32>> = Vec::with_capacity(n);
    let mut next_shared = idx_shared_base;
    for k in kernels {
        if k.kernel.smem_bytes > 0 {
            shared_sec_idx.push(Some(next_shared));
            next_shared += 1;
        } else {
            shared_sec_idx.push(None);
        }
    }
    let total_sections = next_shared as usize;

    let mut shstr = StrTab::new();
    let mut strtab = StrTab::new();

    let sh_name_shstrtab = shstr.add(".shstrtab");
    let sh_name_strtab = shstr.add(".strtab");
    let sh_name_symtab = shstr.add(".symtab");
    let sh_name_nvinfo = shstr.add(".nv.info");

    let mut sh_name_fn_info = Vec::with_capacity(n);
    let mut sh_name_const0 = Vec::with_capacity(n);
    let mut sh_name_text = Vec::with_capacity(n);
    let mut sh_name_shared = Vec::with_capacity(n);

    for (i, spec) in kernels.iter().enumerate() {
        let name = &spec.kernel.name;
        sh_name_fn_info.push(shstr.add(&format!(".nv.info.{name}")));
        sh_name_const0.push(shstr.add(&format!(".nv.constant0.{name}")));
        sh_name_text.push(shstr.add(&format!(".text.{name}")));
        if shared_sec_idx[i].is_some() {
            sh_name_shared.push(Some(shstr.add(&format!(".nv.shared.{name}"))));
        } else {
            sh_name_shared.push(None);
        }
    }

    struct Sym {
        name_off: u32,
        info: u8,
        other: u8,
        shndx: u16,
        value: u64,
        size: u64,
    }
    let mut syms: Vec<Sym> = Vec::new();
    syms.push(Sym { name_off: 0, info: 0, other: 0, shndx: 0, value: 0, size: 0 });

    let mut const0_sym_idx = Vec::with_capacity(n);
    for (i, spec) in kernels.iter().enumerate() {
        let name = &spec.kernel.name;
        let text_sn = strtab.add(&format!(".text.{name}"));
        syms.push(Sym {
            name_off: text_sn,
            info: 0x03, // STB_LOCAL | STT_SECTION
            other: 0,
            shndx: (idx_text_base + i as u32) as u16,
            value: 0,
            size: 0,
        });
        let c0_sn = strtab.add(&format!(".nv.constant0.{name}"));
        let c0_idx = syms.len() as u32;
        const0_sym_idx.push(c0_idx);
        syms.push(Sym {
            name_off: c0_sn,
            info: 0x03,
            other: 0,
            shndx: (idx_const0_base + i as u32) as u16,
            value: 0,
            size: 0,
        });
        if let Some(s_sec) = shared_sec_idx[i] {
            let sh_sn = strtab.add(&format!(".nv.shared.{name}"));
            syms.push(Sym {
                name_off: sh_sn,
                info: 0x03,
                other: 0,
                shndx: s_sec as u16,
                value: 0,
                size: 0,
            });
        }
    }

    let first_global_sym = syms.len() as u32;
    let mut func_sym_idx = Vec::with_capacity(n);
    for (i, spec) in kernels.iter().enumerate() {
        let fn_sn = strtab.add(&spec.kernel.name);
        let f_idx = syms.len() as u32;
        func_sym_idx.push(f_idx);
        syms.push(Sym {
            name_off: fn_sn,
            info: 0x12,  // STB_GLOBAL | STT_FUNC
            other: 0x10, // STO_CUDA_ENTRY
            shndx: (idx_text_base + i as u32) as u16,
            value: 0,
            size: spec.kernel.code.len() as u64,
        });
    }

    let mut symtab_bytes = Vec::with_capacity(syms.len() * 24);
    for s in &syms {
        symtab_bytes.extend_from_slice(&s.name_off.to_le_bytes());
        symtab_bytes.push(s.info);
        symtab_bytes.push(s.other);
        symtab_bytes.extend_from_slice(&s.shndx.to_le_bytes());
        symtab_bytes.extend_from_slice(&s.value.to_le_bytes());
        symtab_bytes.extend_from_slice(&s.size.to_le_bytes());
    }

    // Global `.nv.info`
    let mut nvinfo_bytes = Vec::new();
    for (i, spec) in kernels.iter().enumerate() {
        let f_sym = func_sym_idx[i];
        // EIATTR_REGCOUNT (0x2F)
        nvinfo_bytes.extend_from_slice(&[0x04, 0x2F, 0x08, 0x00]);
        nvinfo_bytes.extend_from_slice(&f_sym.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&spec.kernel.regs.to_le_bytes());
        // EIATTR_FRAME_SIZE (0x11)
        nvinfo_bytes.extend_from_slice(&[0x04, 0x11, 0x08, 0x00]);
        nvinfo_bytes.extend_from_slice(&f_sym.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&0u32.to_le_bytes());
        // EIATTR_MIN_STACK_SIZE (0x12)
        nvinfo_bytes.extend_from_slice(&[0x04, 0x12, 0x08, 0x00]);
        nvinfo_bytes.extend_from_slice(&f_sym.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&0u32.to_le_bytes());
    }

    // Per-kernel `.nv.info.<fn>` and `.nv.constant0.<fn>` (0x160 ABI)
    let mut fn_info_blobs: Vec<Vec<u8>> = Vec::with_capacity(n);
    let mut const0_sizes: Vec<usize> = Vec::with_capacity(n);
    for (i, spec) in kernels.iter().enumerate() {
        let param_bytes: u16 = spec.params.iter().map(|p| p.offset + p.size).max().unwrap_or(0);
        const0_sizes.push((SM8X_CBUF0_PARAM_BASE as usize) + (param_bytes as usize));

        let mut info = Vec::new();
        // EIATTR_PARAM_CBANK (0x0A): [const0_sym_idx, start_off=0x160, param_bytes]
        info.extend_from_slice(&[0x04, 0x0A, 0x08, 0x00]);
        info.extend_from_slice(&const0_sym_idx[i].to_le_bytes());
        info.extend_from_slice(&(SM8X_CBUF0_PARAM_BASE as u16).to_le_bytes());
        info.extend_from_slice(&param_bytes.to_le_bytes());
        // EIATTR_CBANK_PARAM_SIZE (0x19)
        info.extend_from_slice(&[0x03, 0x19]);
        info.extend_from_slice(&param_bytes.to_le_bytes());
        // EIATTR_KPARAM_INFO (0x17) in reverse ordinal order
        for ord in (0..spec.params.len()).rev() {
            let p = spec.params[ord];
            assert!(p.size % 4 == 0 && p.size > 0);
            let flags_and_size: u32 = (((p.size as u32) >> 2) << 20) | (0x1Fu32 << 12);
            info.extend_from_slice(&[0x04, 0x17, 0x0C, 0x00]);
            info.extend_from_slice(&0u32.to_le_bytes());
            info.extend_from_slice(&(ord as u16).to_le_bytes());
            info.extend_from_slice(&p.offset.to_le_bytes());
            info.extend_from_slice(&flags_and_size.to_le_bytes());
        }
        // EIATTR_MAXREG_COUNT (0x1B) = 0x00FF
        info.extend_from_slice(&[0x03, 0x1B, 0xFF, 0x00]);
        // EIATTR_EXIT_INSTR_OFFSETS (0x1C)
        let exit_offs = find_ampere_exit_offsets(&spec.kernel.code);
        if !exit_offs.is_empty() {
            let sz = (exit_offs.len() * 4) as u16;
            info.extend_from_slice(&[0x04, 0x1C]);
            info.extend_from_slice(&sz.to_le_bytes());
            for o in exit_offs {
                info.extend_from_slice(&o.to_le_bytes());
            }
        }
        // EIATTR_CRS_STACK_SIZE (0x1E) = 0
        info.extend_from_slice(&[0x04, 0x1E, 0x04, 0x00, 0, 0, 0, 0]);
        fn_info_blobs.push(info);
    }

    let mut out = vec![0u8; 64];
    let mut shdrs: Vec<SecHdr> = Vec::with_capacity(total_sections);
    shdrs.push(SecHdr {
        name_off: 0,
        sh_type: 0,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: 0,
        sh_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 0,
        sh_entsize: 0,
    });

    let push_sec = |out: &mut Vec<u8>, data: &[u8], align: usize| -> u64 {
        let off = align_up(out.len(), align);
        out.resize(off, 0);
        out.extend_from_slice(data);
        off as u64
    };

    let off_shstr = push_sec(&mut out, &shstr.buf, 1);
    shdrs.push(SecHdr {
        name_off: sh_name_shstrtab,
        sh_type: 3,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: off_shstr,
        sh_size: shstr.buf.len() as u64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });

    let off_str = push_sec(&mut out, &strtab.buf, 1);
    shdrs.push(SecHdr {
        name_off: sh_name_strtab,
        sh_type: 3,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: off_str,
        sh_size: strtab.buf.len() as u64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });

    let off_sym = push_sec(&mut out, &symtab_bytes, 8);
    shdrs.push(SecHdr {
        name_off: sh_name_symtab,
        sh_type: 2,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: off_sym,
        sh_size: symtab_bytes.len() as u64,
        sh_link: idx_strtab,
        sh_info: first_global_sym,
        sh_addralign: 8,
        sh_entsize: 24,
    });

    let off_nvinfo = push_sec(&mut out, &nvinfo_bytes, 4);
    shdrs.push(SecHdr {
        name_off: sh_name_nvinfo,
        sh_type: 0x7000_0000,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: off_nvinfo,
        sh_size: nvinfo_bytes.len() as u64,
        sh_link: idx_symtab,
        sh_info: 0,
        sh_addralign: 4,
        sh_entsize: 0,
    });

    for i in 0..n {
        let off = push_sec(&mut out, &fn_info_blobs[i], 4);
        shdrs.push(SecHdr {
            name_off: sh_name_fn_info[i],
            sh_type: 0x7000_0000,
            sh_flags: 0x40,
            sh_addr: 0,
            sh_offset: off,
            sh_size: fn_info_blobs[i].len() as u64,
            sh_link: idx_symtab,
            sh_info: idx_text_base + (i as u32),
            sh_addralign: 4,
            sh_entsize: 0,
        });
    }

    let load_rx_start = align_up(out.len(), 8);
    out.resize(load_rx_start, 0);

    for i in 0..n {
        let zeros = vec![0u8; const0_sizes[i]];
        let off = push_sec(&mut out, &zeros, 4);
        shdrs.push(SecHdr {
            name_off: sh_name_const0[i],
            sh_type: 1,
            sh_flags: 0x42,
            sh_addr: 0,
            sh_offset: off,
            sh_size: const0_sizes[i] as u64,
            sh_link: 0,
            sh_info: idx_text_base + (i as u32),
            sh_addralign: 4,
            sh_entsize: 0,
        });
    }

    for (i, spec) in kernels.iter().enumerate() {
        let off = push_sec(&mut out, &spec.kernel.code, 128);
        let bar_flags = ((spec.kernel.barriers as u64) & 0x1F) << 20;
        let sh_info = ((spec.kernel.regs & 0xFF) << 24) | (func_sym_idx[i] & 0x00FF_FFFF);
        shdrs.push(SecHdr {
            name_off: sh_name_text[i],
            sh_type: 1,
            sh_flags: 0x6 | bar_flags,
            sh_addr: 0,
            sh_offset: off,
            sh_size: spec.kernel.code.len() as u64,
            sh_link: idx_symtab,
            sh_info,
            sh_addralign: 128,
            sh_entsize: 0,
        });
    }
    let load_rx_end = out.len();

    let load_rw_off = out.len() as u64;
    let mut total_shared_memsz = 0u64;
    for (i, spec) in kernels.iter().enumerate() {
        if let Some(sh_name) = sh_name_shared[i] {
            let sz = spec.kernel.smem_bytes as u64;
            total_shared_memsz += sz;
            shdrs.push(SecHdr {
                name_off: sh_name,
                sh_type: 8,
                sh_flags: 0x43,
                sh_addr: 0,
                sh_offset: load_rw_off,
                sh_size: sz,
                sh_link: 0,
                sh_info: idx_text_base + (i as u32),
                sh_addralign: 32,
                sh_entsize: 0,
            });
        }
    }

    let e_shoff = align_up(out.len(), 8) as u64;
    out.resize(e_shoff as usize, 0);
    assert_eq!(shdrs.len(), total_sections);
    for sh in &shdrs {
        sh.write_to(&mut out);
    }

    let e_phoff = align_up(out.len(), 8) as u64;
    out.resize(e_phoff as usize, 0);
    let ph_num = 3u16;
    let ph_total_bytes = (ph_num as u64) * 56;
    let write_phdr = |out: &mut Vec<u8>,
                      p_type: u32,
                      p_flags: u32,
                      p_offset: u64,
                      p_filesz: u64,
                      p_memsz: u64,
                      p_align: u64| {
        out.extend_from_slice(&p_type.to_le_bytes());
        out.extend_from_slice(&p_flags.to_le_bytes());
        out.extend_from_slice(&p_offset.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&p_filesz.to_le_bytes());
        out.extend_from_slice(&p_memsz.to_le_bytes());
        out.extend_from_slice(&p_align.to_le_bytes());
    };
    let rx_sz = (load_rx_end - load_rx_start) as u64;
    write_phdr(&mut out, 6, 5, e_phoff, ph_total_bytes, ph_total_bytes, 8); // PT_PHDR
    write_phdr(&mut out, 1, 5, load_rx_start as u64, rx_sz, rx_sz, 8); // PT_LOAD RX
    write_phdr(&mut out, 1, 6, load_rw_off, 0, total_shared_memsz, 8); // PT_LOAD RW

    // ELF64 Header (EM_CUDA=190, ELFOSABI_CUDA=0x33, ABI v7, e_version=0x81)
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[7] = 0x33; // ELFOSABI_CUDA
    out[8] = 7; // CUDA ELF ABI v7
    out[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    out[18..20].copy_from_slice(&190u16.to_le_bytes()); // EM_CUDA
    out[20..24].copy_from_slice(&0x81u32.to_le_bytes()); // CUDA 12.x toolkit version (matches ptxas 12.9)
    out[32..40].copy_from_slice(&e_phoff.to_le_bytes());
    out[40..48].copy_from_slice(&e_shoff.to_le_bytes());
    out[48..52].copy_from_slice(&target.elf_flags().to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[54..56].copy_from_slice(&56u16.to_le_bytes());
    out[56..58].copy_from_slice(&ph_num.to_le_bytes());
    out[58..60].copy_from_slice(&64u16.to_le_bytes());
    out[60..62].copy_from_slice(&(total_sections as u16).to_le_bytes());
    out[62..64].copy_from_slice(&(idx_shstrtab as u16).to_le_bytes());

    out
}

/// Parse and validate an Ampere ELF64 `.cubin` emitted by [`emit_sm8x_cubin`] (or `ptxas`).
pub fn parse_sm8x_cubin(data: &[u8], func_name: &str) -> Result<ParsedCubinKernelSm8x, String> {
    if data.len() < 64 || &data[0..4] != b"\x7fELF" || data[4] != 2 || data[5] != 1 {
        return Err("not a 64-bit little-endian ELF/CUBIN".into());
    }
    let e_machine = u16::from_le_bytes(data[18..20].try_into().unwrap());
    if e_machine != 190 {
        return Err(format!("expected EM_CUDA (190), got {e_machine}"));
    }
    let e_flags = u32::from_le_bytes(data[48..52].try_into().unwrap());
    let target = match e_flags & 0xFF {
        80 => AmpereTarget::Sm80,
        86 => AmpereTarget::Sm86,
        other => {
            return Err(format!(
                "unsupported Ampere EF_CUDA_SM code {other} (e_flags=0x{e_flags:08x})"
            ));
        }
    };
    let e_shoff = u64::from_le_bytes(data[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes(data[58..60].try_into().unwrap()) as usize;
    let e_shnum = u16::from_le_bytes(data[60..62].try_into().unwrap()) as usize;
    let e_shstrndx = u16::from_le_bytes(data[62..64].try_into().unwrap()) as usize;
    if e_shoff + e_shnum * e_shentsize > data.len() {
        return Err("section header table out of bounds".into());
    }
    let shstr_h = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = u64::from_le_bytes(data[shstr_h + 24..shstr_h + 32].try_into().unwrap()) as usize;
    let shstr_sz = u64::from_le_bytes(data[shstr_h + 32..shstr_h + 40].try_into().unwrap()) as usize;
    let shstr = &data[shstr_off..shstr_off + shstr_sz];

    let cstr = |off: usize| -> String {
        let end = shstr[off..].iter().position(|&b| b == 0).unwrap_or(shstr.len() - off);
        String::from_utf8_lossy(&shstr[off..off + end]).into_owned()
    };

    let want_text = format!(".text.{func_name}");
    let want_const0 = format!(".nv.constant0.{func_name}");
    let want_shared = format!(".nv.shared.{func_name}");
    let want_info = format!(".nv.info.{func_name}");

    let mut code = Vec::new();
    let mut regs = 0u32;
    let mut barriers = 0u32;
    let mut smem_bytes = 0u32;
    let mut cbuf0_size = 0u32;
    let mut param_cbank_offset = 0u16;
    let mut param_bytes = 0u16;

    for i in 0..e_shnum {
        let h = e_shoff + i * e_shentsize;
        let name_off = u32::from_le_bytes(data[h..h + 4].try_into().unwrap()) as usize;
        let sh_flags = u64::from_le_bytes(data[h + 8..h + 16].try_into().unwrap());
        let sh_offset = u64::from_le_bytes(data[h + 24..h + 32].try_into().unwrap()) as usize;
        let sh_size = u64::from_le_bytes(data[h + 32..h + 40].try_into().unwrap()) as usize;
        let sh_info = u32::from_le_bytes(data[h + 44..h + 48].try_into().unwrap());
        let name = cstr(name_off);

        if name == want_text {
            code = data[sh_offset..sh_offset + sh_size].to_vec();
            regs = sh_info >> 24;
            barriers = ((sh_flags >> 20) & 0x1F) as u32;
        } else if name == want_const0 {
            cbuf0_size = sh_size as u32;
        } else if name == want_shared {
            smem_bytes = sh_size as u32;
        } else if name == want_info {
            let blob = &data[sh_offset..sh_offset + sh_size];
            let mut pos = 0usize;
            while pos + 4 <= blob.len() {
                let fmt = blob[pos];
                let attr = blob[pos + 1];
                match fmt {
                    0x01 | 0x02 => pos += 4,
                    0x03 => {
                        let val = u16::from_le_bytes([blob[pos + 2], blob[pos + 3]]);
                        if attr == 0x19 {
                            param_bytes = val;
                        }
                        pos += 4;
                    }
                    0x04 => {
                        let len = u16::from_le_bytes([blob[pos + 2], blob[pos + 3]]) as usize;
                        if attr == 0x0A && len >= 8 && pos + 12 <= blob.len() {
                            param_cbank_offset =
                                u16::from_le_bytes([blob[pos + 8], blob[pos + 9]]);
                        }
                        pos += 4 + len;
                    }
                    _ => break,
                }
            }
        }
    }

    if code.is_empty() {
        return Err(format!("section `{want_text}` not found in cubin"));
    }

    Ok(ParsedCubinKernelSm8x {
        name: func_name.to_string(),
        target,
        code,
        regs,
        barriers,
        smem_bytes,
        cbuf0_size,
        param_cbank_offset,
        param_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sass_sm8x::{Ctrl, MemWidth, SReg, Sm8xAsm};

    #[test]
    fn roundtrip_sm80_and_sm86_cubin_0x160_abi() {
        for target in [AmpereTarget::Sm80, AmpereTarget::Sm86] {
            let mut a = Sm8xAsm::new(target);
            a.emit_prologue();
            a.s2r(0, SReg::TidX, Ctrl::stall(4).wr(0));
            a.ldc64_param(2, 0x00, Ctrl::stall(2));
            a.lea64_u32_mul_imm(4, 2, 0, 4, 6);
            a.stg(MemWidth::B32, 4, 0, 0, Ctrl::stall(4).wait_bar(0));
            a.exit(Ctrl::stall(5));
            a.bra_self();
            let k = a.finish_kernel("smoke_sm8x", 16, 1, 256, 32);

            let params = [CubinParamSm8x { offset: 0x00, size: 8 }];
            let cubin = emit_sm8x_cubin(
                target,
                &[CubinKernelSpecSm8x { kernel: &k, params: &params }],
            );
            let e_flags = u32::from_le_bytes(cubin[48..52].try_into().unwrap());
            assert_eq!(e_flags, target.elf_flags());

            let parsed = parse_sm8x_cubin(&cubin, "smoke_sm8x").expect("valid cubin");
            assert_eq!(parsed.target, target);
            assert_eq!(parsed.code, k.code);
            assert_eq!(parsed.regs, 16);
            assert_eq!(parsed.barriers, 1);
            assert_eq!(parsed.smem_bytes, 256);
            assert_eq!(parsed.param_cbank_offset, 0x0160);
            assert_eq!(parsed.param_bytes, 8);
            assert_eq!(parsed.cbuf0_size, 0x0160 + 8);
            assert_eq!(find_ampere_exit_offsets(&k.code).len(), 1);
        }
    }

    #[test]
    #[ignore = "exports /tmp/dyalith_sm80.cubin and /tmp/dyalith_sm86.cubin for offline nvdisasm oracle"]
    fn export_all_ampere_cubins_for_nvdisasm() {
        let p_dummy = [
            CubinParamSm8x { offset: 0x00, size: 8 },
            CubinParamSm8x { offset: 0x08, size: 8 },
            CubinParamSm8x { offset: 0x10, size: 8 },
            CubinParamSm8x { offset: 0x18, size: 8 },
        ];
        for (target, ks, path) in [
            (
                AmpereTarget::Sm80,
                crate::kernels_sm8x::all_sm80_kernels(),
                "/tmp/dyalith_sm80.cubin",
            ),
            (
                AmpereTarget::Sm86,
                crate::kernels_sm8x::all_sm86_kernels(),
                "/tmp/dyalith_sm86.cubin",
            ),
        ] {
            let specs: Vec<CubinKernelSpecSm8x<'_>> = ks
                .iter()
                .map(|k| CubinKernelSpecSm8x { kernel: k, params: &p_dummy })
                .collect();
            let cubin = emit_sm8x_cubin(target, &specs);
            std::fs::write(path, &cubin).expect("write cubin");
            println!("wrote {path} ({} bytes, {} kernels)", cubin.len(), ks.len());
        }
    }
}
