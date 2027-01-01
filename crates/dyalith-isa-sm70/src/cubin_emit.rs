//! Pure-Rust NVIDIA Volta (`sm_70`) ELF64 `.cubin` Emitter.
//!
//! Packages raw `sm_70` SASS kernels emitted by `volta-tc-nocuda` into a standard
//! NVIDIA CUDA ELF64 `.cubin` loadable directly by `cuModuleLoadDataEx` / `cuobjdump` / `nvdisasm`
//! with **ZERO `nvcc` and ZERO `ptxas`**!
//!
//! Layout verified 1:1 against CUDA 12.9 `sm_70` cubins:
//! - ELF64 header: `ELFOSABI_CUDA (0x33)`, ABI v7, `ET_EXEC`, `EM_CUDA (190)`, `e_flags = 0x0046_0546` (`sm_70`)
//! - `.shstrtab`, `.strtab`, `.symtab` (local section syms + global `STO_CUDA_ENTRY` `STT_FUNC` syms)
//! - Global `.nv.info` (`EIATTR_REGCOUNT`, `EIATTR_FRAME_SIZE`, `EIATTR_MIN_STACK_SIZE`)
//! - Per-kernel `.nv.info.<fn>` (`EIATTR_SW_WAR`, `EIATTR_CUDA_API_VERSION`, `EIATTR_PARAM_CBANK`,
//!   `EIATTR_CBANK_PARAM_SIZE`, `EIATTR_KPARAM_INFO`[], `EIATTR_MAXREG_COUNT`,
//!   `EIATTR_INT_WARP_WIDE_INSTR_OFFSETS`, `EIATTR_EXIT_INSTR_OFFSETS`, `EIATTR_CRS_STACK_SIZE`)
//! - Per-kernel `.nv.constant0.<fn>`, `.text.<fn>` (`sh_info = (regs << 24) | sym_idx`), `.nv.shared.<fn>`
//! - 4 standard Program Headers (`PT_PHDR`, `PT_LOAD RX`, `PT_LOAD RW`, `PT_LOAD RX`).

#![allow(dead_code)]

use crate::gemm_sm70::GeneratedKernel;

/// One kernel parameter descriptor for `.nv.info.<func>` (`EIATTR_KPARAM_INFO`).
#[derive(Clone, Copy, Debug)]
pub struct CubinParam {
    /// Byte offset inside the parameter block (relative to `c[0x0][0x160]`).
    pub offset: u16,
    /// Parameter size in bytes (`4` or `8`).
    pub size: u16,
}

/// Complete kernel specification for `.cubin` packaging.
pub struct CubinKernelSpec<'a> {
    pub kernel: &'a GeneratedKernel,
    pub params: &'a [CubinParam],
}

/// Standard 44-byte FP16 GEMM ABI: `(A*, B*, C*, M, N, K, alpha, beta)`.
pub const PARAMS_FP16_GEMM: &[CubinParam] = &[
    CubinParam { offset: 0x00, size: 8 },
    CubinParam { offset: 0x08, size: 8 },
    CubinParam { offset: 0x10, size: 8 },
    CubinParam { offset: 0x18, size: 4 },
    CubinParam { offset: 0x1C, size: 4 },
    CubinParam { offset: 0x20, size: 4 },
    CubinParam { offset: 0x24, size: 4 },
    CubinParam { offset: 0x28, size: 4 },
];

/// Standard 48-byte Ternary GEMM / GEMV ABI: `(A*, W2b*, C*, M, N, K, alpha, beta, gamma)`.
pub const PARAMS_TERNARY_GEMM: &[CubinParam] = &[
    CubinParam { offset: 0x00, size: 8 },
    CubinParam { offset: 0x08, size: 8 },
    CubinParam { offset: 0x10, size: 8 },
    CubinParam { offset: 0x18, size: 4 },
    CubinParam { offset: 0x1C, size: 4 },
    CubinParam { offset: 0x20, size: 4 },
    CubinParam { offset: 0x24, size: 4 },
    CubinParam { offset: 0x28, size: 4 },
    CubinParam { offset: 0x2C, size: 4 },
];

/// Standard 40-byte Dual FP32->2-bit Ternary Packer ABI: `(W_f32*, W_2b_fwd*, W_2b_bwd*, gamma*, N, K)`.
pub const PARAMS_PACK_DUAL: &[CubinParam] = &[
    CubinParam { offset: 0x00, size: 8 },
    CubinParam { offset: 0x08, size: 8 },
    CubinParam { offset: 0x10, size: 8 },
    CubinParam { offset: 0x18, size: 8 },
    CubinParam { offset: 0x20, size: 4 },
    CubinParam { offset: 0x24, size: 4 },
];

/// Standard 24-byte Absmean Reduce ABI: `(W_f32*, gamma_out*, total_elems, inv_total_f32)`.
pub const PARAMS_ABSMEAN: &[CubinParam] = &[
    CubinParam { offset: 0x00, size: 8 },
    CubinParam { offset: 0x08, size: 8 },
    CubinParam { offset: 0x10, size: 4 },
    CubinParam { offset: 0x14, size: 4 },
];

/// Standard 56-byte Stream-K FP16 GEMM ABI: `(A*, B*, C*, M, N, K, alpha, beta, total_tiles, k_tiles, grid_n, num_ctas)`.
pub const PARAMS_STREAMK_GEMM: &[CubinParam] = &[
    CubinParam { offset: 0x00, size: 8 },
    CubinParam { offset: 0x08, size: 8 },
    CubinParam { offset: 0x10, size: 8 },
    CubinParam { offset: 0x18, size: 4 },
    CubinParam { offset: 0x1C, size: 4 },
    CubinParam { offset: 0x20, size: 4 },
    CubinParam { offset: 0x24, size: 4 },
    CubinParam { offset: 0x28, size: 4 },
    CubinParam { offset: 0x2C, size: 4 },
    CubinParam { offset: 0x30, size: 4 },
    CubinParam { offset: 0x34, size: 4 },
    CubinParam { offset: 0x38, size: 4 },
];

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

fn find_shfl_war_offsets(code: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    for (i, chunk) in code.chunks_exact(16).enumerate() {
        let lo = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        if (lo & 0x0FFF) == 0x0F89 {
            // Check for Volta WAR `SHFL.IDX PT, RZ, RZ, RZ, RZ` or warp-wide marker at 0x10
            if (i * 16) == 0x10 {
                out.push(0x10);
            }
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

/// Emit a complete, standard NVIDIA `sm_70` ELF64 `.cubin` containing one or more kernels.
pub fn emit_sm70_cubin(kernels: &[CubinKernelSpec<'_>]) -> Vec<u8> {
    assert!(!kernels.is_empty(), "cubin must contain at least one kernel");

    // Section index plan:
    //   0: NULL
    //   1: .shstrtab
    //   2: .strtab
    //   3: .symtab
    //   4: .nv.info
    //   5 .. 5+N-1:             .nv.info.<fn_i>
    //   5+N .. 5+2N-1:          .nv.constant0.<fn_i>
    //   5+2N .. 5+3N-1:         .text.<fn_i>
    //   5+3N .. 5+3N+S-1:       .nv.shared.<fn_i> (only for kernels with smem_bytes > 0)
    let n = kernels.len();
    let idx_shstrtab = 1u32;
    let idx_strtab = 2u32;
    let idx_symtab = 3u32;
    let _idx_nvinfo = 4u32;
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

    // Section names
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

    // Build `.symtab` (24 bytes/entry):
    //   0: NULL
    //   Local section symbols: for each kernel -> .text.<fn>, .nv.constant0.<fn>, [optional .nv.shared.<fn>]
    //   Global function symbols: for each kernel -> <fn> (STT_FUNC, STB_GLOBAL, st_other=0x10 STO_CUDA_ENTRY)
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

    // Build global `.nv.info`
    let mut nvinfo_bytes = Vec::new();
    for (i, spec) in kernels.iter().enumerate() {
        let f_sym = func_sym_idx[i];
        // EIATTR_REGCOUNT (0x2F, SVAL=0x04, len=8): [sym_idx, regs]
        nvinfo_bytes.extend_from_slice(&[0x04, 0x2F, 0x08, 0x00]);
        nvinfo_bytes.extend_from_slice(&f_sym.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&spec.kernel.regs.to_le_bytes());
        // EIATTR_FRAME_SIZE (0x11, SVAL=0x04, len=8): [sym_idx, 0]
        nvinfo_bytes.extend_from_slice(&[0x04, 0x11, 0x08, 0x00]);
        nvinfo_bytes.extend_from_slice(&f_sym.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&0u32.to_le_bytes());
        // EIATTR_MIN_STACK_SIZE (0x12, SVAL=0x04, len=8): [sym_idx, 0]
        nvinfo_bytes.extend_from_slice(&[0x04, 0x12, 0x08, 0x00]);
        nvinfo_bytes.extend_from_slice(&f_sym.to_le_bytes());
        nvinfo_bytes.extend_from_slice(&0u32.to_le_bytes());
    }

    // Build per-kernel `.nv.info.<fn>` and `.nv.constant0.<fn>`
    let mut fn_info_blobs: Vec<Vec<u8>> = Vec::with_capacity(n);
    let mut const0_sizes: Vec<usize> = Vec::with_capacity(n);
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
        // EIATTR_PARAM_CBANK (0x0A): [const0_sym_idx: u32, start_off=0x160: u16, param_bytes: u16]
        info.extend_from_slice(&[0x04, 0x0A, 0x08, 0x00]);
        info.extend_from_slice(&const0_sym_idx[i].to_le_bytes());
        info.extend_from_slice(&0x0160u16.to_le_bytes());
        info.extend_from_slice(&param_bytes.to_le_bytes());
        // EIATTR_CBANK_PARAM_SIZE (0x19, HVAL=0x03): [param_bytes: u16]
        info.extend_from_slice(&[0x03, 0x19]);
        info.extend_from_slice(&param_bytes.to_le_bytes());
        // EIATTR_KPARAM_INFO (0x17, reverse ordinal order matching ptxas/nvcc)
        for ord in (0..spec.params.len()).rev() {
            let p = spec.params[ord];
            assert!(p.size % 4 == 0 && p.size > 0);
            let flags_and_size: u32 = (((p.size as u32) >> 2) << 20) | (0x1Fu32 << 12);
            info.extend_from_slice(&[0x04, 0x17, 0x0C, 0x00]);
            info.extend_from_slice(&0u32.to_le_bytes()); // index = 0
            info.extend_from_slice(&(ord as u16).to_le_bytes());
            info.extend_from_slice(&p.offset.to_le_bytes());
            info.extend_from_slice(&flags_and_size.to_le_bytes());
        }
        // EIATTR_MAXREG_COUNT (0x1B, HVAL=0x03) = 0x00FF
        info.extend_from_slice(&[0x03, 0x1B, 0xFF, 0x00]);
        // EIATTR_INT_WARP_WIDE_INSTR_OFFSETS (0x31) if Volta SHFL WAR at 0x10 is present
        let war_offs = find_shfl_war_offsets(&spec.kernel.code);
        if !war_offs.is_empty() {
            let sz = (war_offs.len() * 4) as u16;
            info.extend_from_slice(&[0x04, 0x31]);
            info.extend_from_slice(&sz.to_le_bytes());
            for o in war_offs {
                info.extend_from_slice(&o.to_le_bytes());
            }
        }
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

    // Lay out file bytes sequentially starting after 64-byte ELF64 header
    let mut out = vec![0u8; 64];
    let mut shdrs: Vec<SecHdr> = Vec::with_capacity(total_sections);
    // [0] NULL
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

    // Helper to append section data with alignment
    let push_sec = |out: &mut Vec<u8>, data: &[u8], align: usize| -> u64 {
        let off = align_up(out.len(), align);
        out.resize(off, 0);
        out.extend_from_slice(data);
        off as u64
    };

    // [1] .shstrtab
    let off_shstr = push_sec(&mut out, &shstr.buf, 1);
    shdrs.push(SecHdr {
        name_off: sh_name_shstrtab,
        sh_type: 3, // SHT_STRTAB
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: off_shstr,
        sh_size: shstr.buf.len() as u64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });

    // [2] .strtab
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

    // [3] .symtab
    let off_sym = push_sec(&mut out, &symtab_bytes, 8);
    shdrs.push(SecHdr {
        name_off: sh_name_symtab,
        sh_type: 2, // SHT_SYMTAB
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: off_sym,
        sh_size: symtab_bytes.len() as u64,
        sh_link: idx_strtab,
        sh_info: first_global_sym,
        sh_addralign: 8,
        sh_entsize: 24,
    });

    // [4] .nv.info
    let off_nvinfo = push_sec(&mut out, &nvinfo_bytes, 4);
    shdrs.push(SecHdr {
        name_off: sh_name_nvinfo,
        sh_type: 0x7000_0000, // SHT_CUDA_INFO
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: off_nvinfo,
        sh_size: nvinfo_bytes.len() as u64,
        sh_link: idx_symtab,
        sh_info: 0,
        sh_addralign: 4,
        sh_entsize: 0,
    });

    // [5 .. 5+N-1] .nv.info.<fn_i>
    for i in 0..n {
        let off = push_sec(&mut out, &fn_info_blobs[i], 4);
        shdrs.push(SecHdr {
            name_off: sh_name_fn_info[i],
            sh_type: 0x7000_0000,
            sh_flags: 0x40, // SHF_INFO_LINK
            sh_addr: 0,
            sh_offset: off,
            sh_size: fn_info_blobs[i].len() as u64,
            sh_link: idx_symtab,
            sh_info: idx_text_base + (i as u32),
            sh_addralign: 4,
            sh_entsize: 0,
        });
    }

    // Begin LOAD RX segment (.nv.constant0.* + .text.*)
    let load_rx_start = align_up(out.len(), 8);
    out.resize(load_rx_start, 0);

    // .nv.constant0.<fn_i>
    for i in 0..n {
        let zeros = vec![0u8; const0_sizes[i]];
        let off = push_sec(&mut out, &zeros, 4);
        shdrs.push(SecHdr {
            name_off: sh_name_const0[i],
            sh_type: 1, // SHT_PROGBITS
            sh_flags: 0x42, // SHF_ALLOC | SHF_INFO_LINK
            sh_addr: 0,
            sh_offset: off,
            sh_size: const0_sizes[i] as u64,
            sh_link: 0,
            sh_info: idx_text_base + (i as u32),
            sh_addralign: 4,
            sh_entsize: 0,
        });
    }

    // .text.<fn_i>
    for (i, spec) in kernels.iter().enumerate() {
        let off = push_sec(&mut out, &spec.kernel.code, 128);
        let bar_flags = ((spec.kernel.barriers as u64) & 0x1F) << 20;
        let sh_info = ((spec.kernel.regs & 0xFF) << 24) | (func_sym_idx[i] & 0x00FF_FFFF);
        shdrs.push(SecHdr {
            name_off: sh_name_text[i],
            sh_type: 1, // SHT_PROGBITS
            sh_flags: 0x6 | bar_flags, // SHF_ALLOC | SHF_EXECINSTR | barrier_count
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

    // .nv.shared.<fn_i> (SHT_NOBITS)
    let load_rw_off = out.len() as u64;
    let mut total_shared_memsz = 0u64;
    for (i, spec) in kernels.iter().enumerate() {
        if let Some(sh_name) = sh_name_shared[i] {
            let sz = spec.kernel.smem_bytes as u64;
            total_shared_memsz += sz;
            shdrs.push(SecHdr {
                name_off: sh_name,
                sh_type: 8, // SHT_NOBITS
                sh_flags: 0x43, // SHF_WRITE | SHF_ALLOC | SHF_INFO_LINK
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

    // Section Header Table (8-byte aligned)
    let e_shoff = align_up(out.len(), 8);
    out.resize(e_shoff, 0);
    assert_eq!(shdrs.len(), total_sections);
    for sh in &shdrs {
        sh.write_to(&mut out);
    }

    // Program Header Table (4 entries x 56 bytes = 224 bytes, right after shdrs)
    let e_phoff = align_up(out.len(), 8);
    out.resize(e_phoff, 0);
    let phdr_bytes = 4 * 56u64;
    let write_phdr = |out: &mut Vec<u8>, p_type: u32, p_flags: u32, p_offset: u64, p_filesz: u64, p_memsz: u64| {
        out.extend_from_slice(&p_type.to_le_bytes());
        out.extend_from_slice(&p_flags.to_le_bytes());
        out.extend_from_slice(&p_offset.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // p_vaddr
        out.extend_from_slice(&0u64.to_le_bytes()); // p_paddr
        out.extend_from_slice(&p_filesz.to_le_bytes());
        out.extend_from_slice(&p_memsz.to_le_bytes());
        out.extend_from_slice(&8u64.to_le_bytes()); // p_align
    };
    // 1. PT_PHDR (6)
    write_phdr(&mut out, 6, 5, e_phoff as u64, phdr_bytes, phdr_bytes);
    // 2. PT_LOAD RX (1) covering constant0 + text
    let rx_sz = (load_rx_end - load_rx_start) as u64;
    write_phdr(&mut out, 1, 5, load_rx_start as u64, rx_sz, rx_sz);
    // 3. PT_LOAD RW (1) covering NOBITS shared memory
    write_phdr(&mut out, 1, 6, load_rw_off, 0, total_shared_memsz);
    // 4. PT_LOAD RX (1) covering PHDR itself
    write_phdr(&mut out, 1, 5, e_phoff as u64, phdr_bytes, phdr_bytes);

    // Patch ELF64 header at bytes 0..64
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
    ehdr[24..32].copy_from_slice(&0u64.to_le_bytes()); // e_entry
    ehdr[32..40].copy_from_slice(&(e_phoff as u64).to_le_bytes());
    ehdr[40..48].copy_from_slice(&(e_shoff as u64).to_le_bytes());
    ehdr[48..52].copy_from_slice(&0x0046_0546u32.to_le_bytes()); // EF_CUDA_SM70 | 64BIT | UNIFIED | VIRTUAL_SM70
    ehdr[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    ehdr[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    ehdr[56..58].copy_from_slice(&4u16.to_le_bytes()); // e_phnum
    ehdr[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    ehdr[60..62].copy_from_slice(&(total_sections as u16).to_le_bytes()); // e_shnum
    ehdr[62..64].copy_from_slice(&(idx_shstrtab as u16).to_le_bytes()); // e_shstrndx
    out[0..64].copy_from_slice(&ehdr);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cubin_elf::load_cubin_kernel;
    use crate::gemm_sm70::SassGemmMode;
    use crate::gemm_v3_sm70::{emit_gemm_64x64warp_sm70, Warp64Tile};
    use crate::ternary_sm70::emit_ternary_gemm_128x128x32_sm70;

    #[test]
    fn test_emit_sm70_cubin_roundtrip() {
        let k1 = emit_gemm_64x64warp_sm70(Warp64Tile::Tile128x128, SassGemmMode::Nn, 3, 2);
        let k2 = emit_ternary_gemm_128x128x32_sm70(3, 2);
        let cubin = emit_sm70_cubin(&[
            CubinKernelSpec { kernel: &k1, params: PARAMS_FP16_GEMM },
            CubinKernelSpec { kernel: &k2, params: PARAMS_TERNARY_GEMM },
        ]);
        let tmp = std::env::temp_dir().join("volta_tc_test_roundtrip.cubin");
        std::fs::write(&tmp, &cubin).expect("write temp cubin");
        let parsed1 = load_cubin_kernel(&tmp, &k1.name).expect("parse k1 back");
        assert_eq!(parsed1.code, k1.code);
        assert_eq!(parsed1.regs, k1.regs);
        assert_eq!(parsed1.smem_bytes, k1.smem_bytes);
        let parsed2 = load_cubin_kernel(&tmp, &k2.name).expect("parse k2 back");
        assert_eq!(parsed2.code, k2.code);
        assert_eq!(parsed2.regs, k2.regs);
        assert_eq!(parsed2.smem_bytes, k2.smem_bytes);
        let _ = std::fs::remove_file(&tmp);
    }
}
