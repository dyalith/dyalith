//! Pure-Rust NVIDIA Turing (`sm_75`) ELF64 `.cubin` Emitter & Parser.
//!
//! Packages raw `sm_75` SASS kernels into a standard CUDA ELF64 `.cubin` loadable directly
//! by `nvdisasm -b SM75` / `cuobjdump` / CUDA Driver API with **zero `ptxas` and zero `nvcc`**.
//!
//! Header flags verified bit-exact against CUDA 12.9 `ptxas -arch=sm_75`:
//! - `ELFOSABI_CUDA = 0x33`, ABI v7, `ET_EXEC`, `EM_CUDA = 190`, `e_version = 0x81` (CUDA 12.9)
//! - `e_flags = 0x004B_054B` (`EF_CUDA_SM75 = 75 = 0x4B`, 64-bit, unified texmode, virtual `sm_75`)
//! - Parameter constant bank: `c[0x0][0x160]` (`EIATTR_PARAM_CBANK = 0x0A`)
//!
//! License: MIT-NoClaude-OpenAI-1.0.

#![allow(dead_code)]

use std::fs;
use std::path::Path;

use crate::sass_sm75::GeneratedKernelSm75;

/// ELF `e_flags` matching CUDA 12.9 `ptxas -arch=sm_75` (`EF_CUDA_SM75 = 75 = 0x4B`).
pub const EF_CUDA_SM75: u32 = 0x004B_054B;

/// One kernel parameter descriptor for `.nv.info.<func>` (`EIATTR_KPARAM_INFO`).
#[derive(Clone, Copy, Debug)]
pub struct CubinParamSm75 {
    /// Byte offset relative to `c[0x0][0x160]`.
    pub offset: u16,
    /// Size in bytes (multiple of 4, e.g., `4` or `8`).
    pub size: u16,
}

/// Complete kernel specification for `.cubin` packaging.
pub struct CubinKernelSpecSm75<'a> {
    pub kernel: &'a GeneratedKernelSm75,
    pub params: &'a [CubinParamSm75],
}

/// Parsed kernel extracted from a `sm_75` ELF64 `.cubin`.
#[derive(Clone, Debug)]
pub struct ParsedCubinKernelSm75 {
    pub name: String,
    pub code: Vec<u8>,
    pub smem_bytes: u32,
    pub regs: u32,
    pub barriers: u32,
    pub cbuf0_size: u32,
}

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        v
    } else {
        (v + align - 1) & !(align - 1)
    }
}

fn find_exit_offsets(code: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    for (i, chunk) in code.chunks_exact(16).enumerate() {
        let lo = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        if (lo & 0x0FFF) == 0x094D {
            out.push((i * 16) as u32);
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

/// Emit a complete NVIDIA Turing (`sm_75`) ELF64 `.cubin` containing one or more kernels.
pub fn emit_sm75_cubin(kernels: &[CubinKernelSpecSm75<'_>]) -> Vec<u8> {
    assert!(!kernels.is_empty(), "cubin must contain at least one kernel");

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
        sh_name_shared.push(shared_sec_idx[i].map(|_| shstr.add(&format!(".nv.shared.{name}"))));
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
            info: 0x03,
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
            info: 0x12, // STB_GLOBAL | STT_FUNC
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

    let mut nvinfo_bytes = Vec::new();
    for (i, spec) in kernels.iter().enumerate() {
        let f_sym = func_sym_idx[i];
        nvinfo_bytes.extend_from_slice(&[0x04, 0x2F, 0x08, 0x00]); // EIATTR_REGCOUNT
        nvinfo_bytes.extend_from_slice(&f_sym.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&spec.kernel.regs.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&[0x04, 0x11, 0x08, 0x00]); // EIATTR_FRAME_SIZE
        nvinfo_bytes.extend_from_slice(&f_sym.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&0u32.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&[0x04, 0x12, 0x08, 0x00]); // EIATTR_MIN_STACK_SIZE
        nvinfo_bytes.extend_from_slice(&f_sym.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&0u32.to_le_bytes());
    }

    let mut fn_info_blobs = Vec::with_capacity(n);
    let mut const0_sizes = Vec::with_capacity(n);
    for (i, spec) in kernels.iter().enumerate() {
        let param_bytes: u16 = spec
            .params
            .iter()
            .map(|p| p.offset + p.size)
            .max()
            .unwrap_or(0);
        const0_sizes.push(0x160 + (param_bytes as usize));

        let mut info = Vec::new();
        // EIATTR_SW_WAR (0x36) = 1
        info.extend_from_slice(&[0x04, 0x36, 0x04, 0x00]);
        info.extend_from_slice(&1u32.to_le_bytes());
        // EIATTR_CUDA_API_VERSION (0x37) = 0x81 (CUDA 12.9)
        info.extend_from_slice(&[0x04, 0x37, 0x04, 0x00]);
        info.extend_from_slice(&0x81u32.to_le_bytes());
        // EIATTR_PARAM_CBANK (0x0A): [const0_sym_idx, 0x160, param_bytes]
        info.extend_from_slice(&[0x04, 0x0A, 0x08, 0x00]);
        info.extend_from_slice(&const0_sym_idx[i].to_le_bytes());
        info.extend_from_slice(&0x0160u16.to_le_bytes());
        info.extend_from_slice(&param_bytes.to_le_bytes());
        // EIATTR_CBANK_PARAM_SIZE (0x19)
        info.extend_from_slice(&[0x03, 0x19]);
        info.extend_from_slice(&param_bytes.to_le_bytes());
        // EIATTR_KPARAM_INFO (0x17, reverse ordinal order matching ptxas)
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
        let exit_offs = find_exit_offsets(&spec.kernel.code);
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

    let e_shoff = align_up(out.len(), 8);
    out.resize(e_shoff, 0);
    assert_eq!(shdrs.len(), total_sections);
    for sh in &shdrs {
        sh.write_to(&mut out);
    }

    let e_phoff = align_up(out.len(), 8);
    out.resize(e_phoff, 0);
    let phdr_bytes = 4 * 56u64;
    let write_phdr = |out: &mut Vec<u8>, p_type: u32, p_flags: u32, p_offset: u64, p_filesz: u64, p_memsz: u64| {
        out.extend_from_slice(&p_type.to_le_bytes());
        out.extend_from_slice(&p_flags.to_le_bytes());
        out.extend_from_slice(&p_offset.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&p_filesz.to_le_bytes());
        out.extend_from_slice(&p_memsz.to_le_bytes());
        out.extend_from_slice(&8u64.to_le_bytes());
    };
    write_phdr(&mut out, 6, 5, e_phoff as u64, phdr_bytes, phdr_bytes);
    let rx_sz = (load_rx_end - load_rx_start) as u64;
    write_phdr(&mut out, 1, 5, load_rx_start as u64, rx_sz, rx_sz);
    write_phdr(&mut out, 1, 6, load_rw_off, 0, total_shared_memsz);
    write_phdr(&mut out, 1, 5, e_phoff as u64, phdr_bytes, phdr_bytes);

    let mut ehdr = [0u8; 64];
    ehdr[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    ehdr[4] = 2; // ELFCLASS64
    ehdr[5] = 1; // ELFDATA2LSB
    ehdr[6] = 1; // EV_CURRENT
    ehdr[7] = 0x33; // ELFOSABI_CUDA
    ehdr[8] = 7; // CUDA ABI v7
    ehdr[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    ehdr[18..20].copy_from_slice(&190u16.to_le_bytes()); // EM_CUDA
    ehdr[20..24].copy_from_slice(&0x81u32.to_le_bytes()); // e_version (CUDA 12.9)
    ehdr[24..32].copy_from_slice(&0u64.to_le_bytes());
    ehdr[32..40].copy_from_slice(&(e_phoff as u64).to_le_bytes());
    ehdr[40..48].copy_from_slice(&(e_shoff as u64).to_le_bytes());
    ehdr[48..52].copy_from_slice(&EF_CUDA_SM75.to_le_bytes());
    ehdr[52..54].copy_from_slice(&64u16.to_le_bytes());
    ehdr[54..56].copy_from_slice(&56u16.to_le_bytes());
    ehdr[56..58].copy_from_slice(&4u16.to_le_bytes());
    ehdr[58..60].copy_from_slice(&64u16.to_le_bytes());
    ehdr[60..62].copy_from_slice(&(total_sections as u16).to_le_bytes());
    ehdr[62..64].copy_from_slice(&(idx_shstrtab as u16).to_le_bytes());
    out[0..64].copy_from_slice(&ehdr);
    out
}

fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}
fn cstr(table: &[u8], off: usize) -> String {
    let end = table[off..].iter().position(|&c| c == 0).unwrap_or(table.len() - off);
    String::from_utf8_lossy(&table[off..off + end]).into_owned()
}

/// Minimal ELF64 `.cubin` reader validating `EF_CUDA_SM75`.
pub fn load_cubin_kernel_sm75(path: &Path, func_name: &str) -> Result<ParsedCubinKernelSm75, String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() < 64 || &data[0..4] != b"\x7fELF" || data[4] != 2 || data[5] != 1 {
        return Err("not a 64-bit little-endian ELF/CUBIN".into());
    }
    let e_flags = rd_u32(&data, 48);
    if (e_flags & 0xFF) != 75 {
        return Err(format!("expected EF_CUDA_SM75 (75), got e_flags=0x{e_flags:08x}"));
    }

    let e_shoff = rd_u64(&data, 40) as usize;
    let e_shentsize = rd_u16(&data, 58) as usize;
    let e_shnum = rd_u16(&data, 60) as usize;
    let e_shstrndx = rd_u16(&data, 62) as usize;

    let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = rd_u64(&data, shstr_hdr + 24) as usize;
    let shstr_sz = rd_u64(&data, shstr_hdr + 32) as usize;
    let shstr = &data[shstr_off..shstr_off + shstr_sz];

    let text_name = format!(".text.{func_name}");
    let const0_name = format!(".nv.constant0.{func_name}");
    let shared_name = format!(".nv.shared.{func_name}");

    let mut code = Vec::new();
    let mut smem_bytes = 0u32;
    let mut regs = 0u32;
    let mut barriers = 0u32;
    let mut cbuf0_size = 0x160u32;

    for i in 0..e_shnum {
        let h = e_shoff + i * e_shentsize;
        let sh_name = rd_u32(&data, h) as usize;
        let sh_flags = rd_u64(&data, h + 8);
        let sh_offset = rd_u64(&data, h + 24) as usize;
        let sh_size = rd_u64(&data, h + 32) as usize;
        let sh_info = rd_u32(&data, h + 44);
        let name = cstr(shstr, sh_name);

        if name == text_name {
            code = data[sh_offset..sh_offset + sh_size].to_vec();
            regs = sh_info >> 24;
            barriers = ((sh_flags >> 20) & 0x1F) as u32;
        } else if name == const0_name {
            cbuf0_size = sh_size as u32;
        } else if name == shared_name {
            smem_bytes = sh_size as u32;
        }
    }

    if code.is_empty() {
        return Err(format!("section `{text_name}` not found in {}", path.display()));
    }
    Ok(ParsedCubinKernelSm75 {
        name: func_name.to_string(),
        code,
        smem_bytes,
        regs,
        barriers,
        cbuf0_size,
    })
}
