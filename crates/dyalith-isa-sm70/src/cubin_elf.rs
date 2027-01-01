//! Minimal pure-Rust 64-bit ELF/CUBIN parser (zero dependencies, zero libcuda.so).
//! Extracts raw `.text.<fn>`, `.nv.constant2.<fn>`, `.nv.shared.<fn>`, `regs`, `barriers`,
//! and `cbuf0_size` for direct Volta `0xC3C0` `QMDV02_02` execution.

#![allow(dead_code)]

use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct CubinKernel {
    pub name: String,
    pub code: Vec<u8>,
    pub const2: Vec<u8>,
    pub smem_bytes: u32,
    pub regs: u32,
    pub barriers: u32,
    pub cbuf0_size: u32,
    pub slm_bytes: u32,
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

pub fn load_cubin_kernel(path: &Path, func_name: &str) -> Result<CubinKernel, String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() < 64 || &data[0..4] != b"\x7fELF" || data[4] != 2 || data[5] != 1 {
        return Err("not a 64-bit little-endian ELF/CUBIN".into());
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
    let const2_name = format!(".nv.constant2.{func_name}");
    let const0_name = format!(".nv.constant0.{func_name}");
    let shared_name = format!(".nv.shared.{func_name}");

    let mut code = Vec::new();
    let mut const2 = Vec::new();
    let mut smem_bytes = 0u32;
    let mut regs = 0u32;
    let mut barriers = 1u32;
    let mut cbuf0_size = 0x1A0u32;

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
            regs = sh_info >> 24; // SHI_REGISTERS
            // Volta ELF encodes barrier count in sh_flags bits [24:20] (SHF_BARRIERS)
            let b = ((sh_flags >> 20) & 0x1F) as u32;
            barriers = b.max(1);
        } else if name == const2_name {
            const2 = data[sh_offset..sh_offset + sh_size].to_vec();
        } else if name == const0_name {
            cbuf0_size = sh_size as u32;
        } else if name == shared_name {
            smem_bytes = sh_size as u32;
        }
    }

    if code.is_empty() {
        return Err(format!("section `{text_name}` not found in {}", path.display()));
    }

    Ok(CubinKernel {
        name: func_name.to_string(),
        code,
        const2,
        smem_bytes,
        regs,
        barriers,
        cbuf0_size,
        slm_bytes: 0,
    })
}
