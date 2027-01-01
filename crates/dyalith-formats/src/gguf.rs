//! Zero-dependency, zero-copy `mmap` GGUF v2/v3 parser (supports multi-part GGUFs,
//! `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q4_K`, `IQ2_XXS`, `IQ1_S`, `MXFP4`).

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use dyalith_core::dtype::{f16_to_f32, f32_to_bf16, f32_to_f16, ue8m0_to_f32};
use crate::safetensors::MmapFile;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    Tq1_0 = 34,
    Tq2_0 = 35,
    Mxfp4 = 39,
    Unknown = 0xFFFF_FFFF,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            39 => Self::Mxfp4,
            _ => Self::Unknown,
        }
    }

    /// `(block_elems, block_bytes)` for computing exact byte size of a tensor.
    pub const fn block_spec(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 | Self::I32 => Some((1, 4)),
            Self::F16 | Self::Bf16 | Self::I16 => Some((1, 2)),
            Self::I8 => Some((1, 1)),
            Self::I64 | Self::F64 => Some((1, 8)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 292)),
            Self::Iq2Xxs => Some((256, 66)),
            Self::Iq2Xs => Some((256, 74)),
            Self::Iq3Xxs => Some((256, 98)),
            Self::Iq1S => Some((256, 50)),
            Self::Iq4Nl => Some((32, 18)),
            Self::Iq3S => Some((256, 110)),
            Self::Iq2S => Some((256, 82)),
            Self::Iq4Xs => Some((256, 136)),
            Self::Iq1M => Some((256, 56)),
            Self::Tq1_0 => Some((256, 54)),
            Self::Tq2_0 => Some((256, 66)),
            Self::Mxfp4 => Some((32, 17)),
            Self::Unknown => None,
        }
    }

    pub fn tensor_nbytes(self, nelems: usize) -> Option<usize> {
        let (be, bb) = self.block_spec()?;
        Some(((nelems + be - 1) / be) * bb)
    }
}

#[derive(Debug, Clone)]
pub enum GgufMetaVal {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayLen(u32, usize), // (elem_type, count) — skipped fast to avoid allocating giant vocab arrays
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub shard_idx: usize,
    pub ggml_type: GgmlType,
    pub dims: Vec<u64>,
    pub file_offset: usize,
    pub nbytes: usize,
}

pub struct GgufShard {
    pub path: PathBuf,
    pub mmap: MmapFile,
    pub version: u32,
    pub alignment: usize,
    pub data_start: usize,
}

pub struct GgufSet {
    pub shards: Vec<GgufShard>,
    pub metadata: HashMap<String, GgufMetaVal>,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

struct Cursor<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.i + n > self.b.len() {
            return Err(format!("GGUF EOF at {} needing {n}", self.i));
        }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|e| format!("GGUF utf8 error: {e}"))
    }
    fn skip_typed(&mut self, ty: u32) -> Result<(), String> {
        match ty {
            0 | 1 | 7 => {
                self.take(1)?;
            }
            2 | 3 => {
                self.take(2)?;
            }
            4 | 5 | 6 => {
                self.take(4)?;
            }
            10 | 11 | 12 => {
                self.take(8)?;
            }
            8 => {
                let len = self.u64()? as usize;
                self.take(len)?;
            }
            9 => {
                let et = self.u32()?;
                let cnt = self.u64()? as usize;
                for _ in 0..cnt {
                    self.skip_typed(et)?;
                }
            }
            _ => return Err(format!("GGUF unknown metadata type {ty}")),
        }
        Ok(())
    }
    fn read_val(&mut self, ty: u32) -> Result<GgufMetaVal, String> {
        Ok(match ty {
            0 => GgufMetaVal::U8(self.u8()?),
            1 => GgufMetaVal::I8(self.u8()? as i8),
            2 => GgufMetaVal::U16(self.u16()?),
            3 => GgufMetaVal::I16(self.u16()? as i16),
            4 => GgufMetaVal::U32(self.u32()?),
            5 => GgufMetaVal::I32(self.u32()? as i32),
            6 => GgufMetaVal::F32(f32::from_bits(self.u32()?)),
            7 => GgufMetaVal::Bool(self.u8()? != 0),
            8 => GgufMetaVal::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let cnt = self.u64()? as usize;
                // Fixed-size element fast skip
                match et {
                    0 | 1 | 7 => {
                        self.take(cnt)?;
                    }
                    2 | 3 => {
                        self.take(cnt * 2)?;
                    }
                    4 | 5 | 6 => {
                        self.take(cnt * 4)?;
                    }
                    10 | 11 | 12 => {
                        self.take(cnt * 8)?;
                    }
                    _ => {
                        for _ in 0..cnt {
                            self.skip_typed(et)?;
                        }
                    }
                }
                GgufMetaVal::ArrayLen(et, cnt)
            }
            10 => GgufMetaVal::U64(self.u64()?),
            11 => GgufMetaVal::I64(self.u64()? as i64),
            12 => GgufMetaVal::F64(f64::from_bits(self.u64()?)),
            _ => return Err(format!("GGUF unsupported value type {ty}")),
        })
    }
}

impl GgufSet {
    pub fn open_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut set = Self { shards: Vec::new(), metadata: HashMap::new(), tensors: HashMap::new() };
        set.add_shard(path.as_ref())?;
        Ok(set)
    }

    pub fn open_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let mut paths = Vec::new();
        let entries = std::fs::read_dir(dir.as_ref())
            .map_err(|e| format!("read_dir({}): {e}", dir.as_ref().display()))?;
        for ent in entries {
            let p = ent.map_err(|e| format!("dir entry: {e}"))?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
                paths.push(p);
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(format!("no .gguf files in {}", dir.as_ref().display()));
        }
        let mut set = Self { shards: Vec::with_capacity(paths.len()), metadata: HashMap::new(), tensors: HashMap::new() };
        for p in paths {
            set.add_shard(&p)?;
        }
        Ok(set)
    }

    fn add_shard(&mut self, path: &Path) -> Result<(), String> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_bytes();
        let mut c = Cursor { b: bytes, i: 0 };
        if c.take(4)? != GGUF_MAGIC {
            return Err(format!("not a GGUF file: {}", path.display()));
        }
        let version = c.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version} in {}", path.display()));
        }
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;

        let mut alignment: usize = 32;
        for _ in 0..n_kv {
            let k = c.string()?;
            let ty = c.u32()?;
            let v = c.read_val(ty)?;
            if k == "general.alignment" {
                if let GgufMetaVal::U32(a) = v {
                    alignment = (a as usize).max(1);
                }
            }
            self.metadata.entry(k).or_insert(v);
        }

        let mut raw_tensors: Vec<(String, Vec<u64>, GgmlType, usize)> = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let ndims = c.u32()? as usize;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(c.u64()?);
            }
            let ty = GgmlType::from_u32(c.u32()?);
            let rel_off = c.u64()? as usize;
            raw_tensors.push((name, dims, ty, rel_off));
        }

        let data_start = (c.i + alignment - 1) & !(alignment - 1);
        let shard_idx = self.shards.len();

        for (name, dims, ggml_type, rel_off) in raw_tensors {
            let nelems: usize = dims.iter().copied().fold(1u64, |a, b| a.saturating_mul(b)) as usize;
            let nbytes = ggml_type.tensor_nbytes(nelems).unwrap_or(0);
            let file_offset = data_start + rel_off;
            if file_offset + nbytes > bytes.len() {
                return Err(format!(
                    "GGUF tensor '{name}' range [{file_offset}, {}) exceeds file size {}",
                    file_offset + nbytes,
                    bytes.len()
                ));
            }
            self.tensors.insert(
                name,
                GgufTensorInfo { shard_idx, ggml_type, dims, file_offset, nbytes },
            );
        }

        self.shards.push(GgufShard {
            path: path.to_path_buf(),
            mmap,
            version,
            alignment,
            data_start,
        });
        Ok(())
    }

    pub fn bytes(&self, name: &str) -> Result<(&GgufTensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("GGUF tensor '{name}' not found"))?;
        let shard = &self.shards[info.shard_idx];
        let slice = &shard.mmap.as_bytes()[info.file_offset..info.file_offset + info.nbytes];
        Ok((info, slice))
    }
}

// ============================================================================
// Standard GGML Quantization Tables & Exact Reference Dequant / Requant Math
// (`IQ2_XXS`, `Q8_0`, `Q6_K`, `Q8_0 -> FP8 E4M3FN + UE8M0 32×32`, `Q8_0 -> BF16`)
// ============================================================================

pub use dyalith_core::iq2_lut::{iq2xs_signs, IQ2XXS_GRID};


/// Pre-expanded `7,168 B` Volta SMEM/VRAM LUT for zero-`PRMT` `IQ2_XXS` SASS unpack:
/// - `[0..4096)`:    `256 × 4 u32` (`FP16x2` magnitudes `grid[j] / 32.0`: `{0.25, 0.78125, 1.34375}` — prefill HMMA!)
/// - `[4096..6144)`: `128 × 4 u32` (IEEE FP16x2 sign-bit XOR masks for `ksigns_iq2xs[0..128]`).
/// - `[6144..7168)`: `256 × 1 u32` (`1,024 B` 1-bank `LDS.32` `code32` LUT: 2-bit codes `c ∈ {0, 2, 3}` packed at
///   bits `{0..7, 16..23}` so `0x3400_3400 + lane * {0x0320, 0x00C8, 0x0032}` yields exact `{0x3400, 0x3A40, 0x3D60}`!)
pub fn build_iq2_gpu_lut_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(7168);
    for &g in &IQ2XXS_GRID {
        let bytes = g.to_le_bytes();
        for pair in 0..4 {
            let lo = f32_to_f16((bytes[2 * pair] as f32) * (1.0 / 32.0)) as u32;
            let hi = f32_to_f16((bytes[2 * pair + 1] as f32) * (1.0 / 32.0)) as u32;
            out.extend_from_slice(&((hi << 16) | lo).to_le_bytes());
        }
    }
    for s in 0u8..128u8 {
        let bits = iq2xs_signs(s);
        for pair in 0..4 {
            let m_lo = if (bits & (1u8 << (2 * pair))) != 0 { 0x0000_8000u32 } else { 0 };
            let m_hi = if (bits & (1u8 << (2 * pair + 1))) != 0 { 0x8000_0000u32 } else { 0 };
            out.extend_from_slice(&(m_lo | m_hi).to_le_bytes());
        }
    }
    for &g in &IQ2XXS_GRID {
        let bytes = g.to_le_bytes();
        let mut code32 = 0u32;
        for j in 0..8usize {
            let c: u32 = match bytes[j] {
                0x08 => 0,
                0x19 => 2,
                0x2B => 3,
                other => panic!("unexpected IQ2XXS_GRID byte 0x{other:02x}"),
            };
            let shift = if (j & 1) == 0 { (j / 2) * 2 } else { 16 + (j / 2) * 2 };
            code32 |= c << shift;
        }
        out.extend_from_slice(&code32.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 7168);
    out
}

/// Exact bit-for-bit GGML `IQ2_XXS` row dequantization (`66 B / 256 weights`).
pub fn dequant_iq2_xxs_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 66);
    for i in 0..nb {
        let blk = &blk_bytes[i * 66..(i + 1) * 66];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for ib32 in 0..8 {
            let o = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([blk[o], blk[o + 1], blk[o + 2], blk[o + 3]]);
            let aux1 = u32::from_le_bytes([blk[o + 4], blk[o + 5], blk[o + 6], blk[o + 7]]);
            let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
            for l in 0..4 {
                let g_idx = ((aux0 >> (8 * l)) & 0xFF) as usize;
                let g_bytes = IQ2XXS_GRID[g_idx].to_le_bytes();
                let signs = iq2xs_signs(((aux1 >> (7 * l)) & 0x7F) as u8);
                let dst = &mut out[i * 256 + ib32 * 32 + l * 8..i * 256 + ib32 * 32 + l * 8 + 8];
                for j in 0..8 {
                    let sgn = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[j] = db * (g_bytes[j] as f32) * sgn;
                }
            }
        }
    }
}

/// Exact GGML `Q8_0` row dequantization (`34 B / 32 weights`: `[d: f16, qs: [i8; 32]]`).
pub fn dequant_q8_0_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 32 == 0);
    let nb = out.len() / 32;
    debug_assert_eq!(blk_bytes.len(), nb * 34);
    for b in 0..nb {
        let blk = &blk_bytes[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..32 {
            dst[j] = d * (blk[2 + j] as i8 as f32);
        }
    }
}

/// Exact GGML `Q6_K` single-block (`210 B` -> `256` FP16 weights) dequantization for `Maya-S` Engram rows!
#[inline]
pub fn dequant_q6_k_block_f16(blk: &[u8], out_f16: &mut [u16]) {
    debug_assert_eq!(blk.len(), 210);
    debug_assert_eq!(out_f16.len(), 256);
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
    for half in 0..2 {
        let ql_o = half * 64;
        let qh_o = half * 32;
        let sc_o = half * 8;
        let y_o = half * 128;
        for l in 0..32 {
            let is = l / 16;
            let qhl = qh[qh_o + l];
            let qll0 = ql[ql_o + l];
            let qll32 = ql[ql_o + l + 32];
            let q1 = ((qll0 & 0x0F) | (((qhl >> 0) & 3) << 4)) as i32 - 32;
            let q2 = ((qll32 & 0x0F) | (((qhl >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((qll0 >> 4) | (((qhl >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((qll32 >> 4) | (((qhl >> 6) & 3) << 4)) as i32 - 32;
            out_f16[y_o + l] = f32_to_f16(d * (sc[sc_o + is] as i8 as f32) * (q1 as f32));
            out_f16[y_o + l + 32] = f32_to_f16(d * (sc[sc_o + is + 2] as i8 as f32) * (q2 as f32));
            out_f16[y_o + l + 64] = f32_to_f16(d * (sc[sc_o + is + 4] as i8 as f32) * (q3 as f32));
            out_f16[y_o + l + 96] = f32_to_f16(d * (sc[sc_o + is + 6] as i8 as f32) * (q4 as f32));
        }
    }
}

/// Exact IEEE `FP32 -> FP8 E4M3FN` (bias=7, max finite 448.0, round-to-nearest-even).
#[inline]
pub fn f32_to_f8_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs();
    if ax >= 448.0 {
        return sign | 0x7E;
    }
    if ax < (1.0 / 1024.0) {
        return sign;
    }
    if ax < (1.0 / 64.0) {
        // Subnormal: man * 2^-9, round-to-nearest-even
        let scaled = ax * 512.0;
        let floor = scaled.floor();
        let rem = scaled - floor;
        let mut man = floor as u8;
        if rem > 0.5 || (rem == 0.5 && (man & 1) != 0) {
            man += 1;
        }
        return if man >= 8 { sign | 0x08 } else { sign | man };
    }
    let bits = ax.to_bits();
    let exp_f32 = ((bits >> 23) & 0xFF) as i32;
    let man_f32 = bits & 0x007F_FFFF;
    let mut e = exp_f32 - 127 + 7; // 1..=15
    // 3 mantissa bits = bits[22..20]; round bit = bit 19, sticky = bits[18..0]
    let top3 = man_f32 >> 20;
    let round_bit = (man_f32 >> 19) & 1;
    let sticky = if (man_f32 & 0x0007_FFFF) != 0 { 1 } else { 0 };
    let lsb = top3 & 1;
    let mut m = top3 + (round_bit & (sticky | lsb));
    if m == 8 {
        m = 0;
        e += 1;
    }
    if e > 15 || (e == 15 && m >= 7) {
        return sign | 0x7E;
    }
    sign | ((e as u8) << 3) | (m as u8)
}

/// Convert a row-major `Q8_0` `[n, k]` slice (`n % 32 == 0, k % 32 == 0`) directly into native
/// DeepSeek `FP8 E4M3FN [n, k] + UE8M0 [n/32, k/32]` for zero-rewrite Volta `sm_70` FP8 GPU kernels!
pub fn convert_q8_0_to_fp8_block32(raw_q8: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(n % 32 == 0 && k % 32 == 0);
    let kb = k / 32;
    let nb = n / 32;
    let row_q8_bytes = kb * 34;
    assert_eq!(raw_q8.len(), n * row_q8_bytes);

    let mut w_out = vec![0u8; n * k];
    let mut s_out = vec![0u8; nb * kb];
    let mut tile = [0.0f32; 32 * 32];

    for rb in 0..nb {
        for cb in 0..kb {
            let mut max_abs = 0.0f32;
            for rr in 0..32 {
                let row = rb * 32 + rr;
                let boff = row * row_q8_bytes + cb * 34;
                let d = f16_to_f32(u16::from_le_bytes([raw_q8[boff], raw_q8[boff + 1]]));
                for cc in 0..32 {
                    let v = d * (raw_q8[boff + 2 + cc] as i8 as f32);
                    tile[rr * 32 + cc] = v;
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
            }
            let e: u8 = if max_abs <= 1e-30 {
                127
            } else {
                let need = (max_abs / 448.0).log2().ceil() as i32 + 127;
                need.clamp(1, 254) as u8
            };
            s_out[rb * kb + cb] = e;
            let inv_s = 1.0f32 / ue8m0_to_f32(e);
            for rr in 0..32 {
                let dst_row = (rb * 32 + rr) * k + cb * 32;
                for cc in 0..32 {
                    w_out[dst_row + cc] = f32_to_f8_e4m3(tile[rr * 32 + cc] * inv_s);
                }
            }
        }
    }
    (w_out, s_out)
}

/// Convert a row-major `Q8_0` `[n, k]` slice (`k % 32 == 0`) into contiguous `BF16` bytes (`2 * n * k`).
pub fn convert_q8_0_to_bf16(raw_q8: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(k % 32 == 0);
    let kb = k / 32;
    let row_q8_bytes = kb * 34;
    assert_eq!(raw_q8.len(), n * row_q8_bytes);
    let mut out = vec![0u8; n * k * 2];
    for r in 0..n {
        for b in 0..kb {
            let boff = r * row_q8_bytes + b * 34;
            let d = f16_to_f32(u16::from_le_bytes([raw_q8[boff], raw_q8[boff + 1]]));
            let dst_base = (r * k + b * 32) * 2;
            for j in 0..32 {
                let bf = f32_to_bf16(d * (raw_q8[boff + 2 + j] as i8 as f32)).to_le_bytes();
                out[dst_base + j * 2] = bf[0];
                out[dst_base + j * 2 + 1] = bf[1];
            }
        }
    }
    out
}

/// Convert contiguous `F32` little-endian bytes into contiguous `BF16` little-endian bytes (`len / 2`).
pub fn convert_f32_to_bf16(raw_f32: &[u8]) -> Vec<u8> {
    assert!(raw_f32.len() % 4 == 0);
    let n = raw_f32.len() / 4;
    let mut out = vec![0u8; n * 2];
    for i in 0..n {
        let v = f32::from_le_bytes([
            raw_f32[4 * i],
            raw_f32[4 * i + 1],
            raw_f32[4 * i + 2],
            raw_f32[4 * i + 3],
        ]);
        let bf = f32_to_bf16(v).to_le_bytes();
        out[2 * i] = bf[0];
        out[2 * i + 1] = bf[1];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_core::dtype::f8_e4m3_to_f32;
    use crate::safetensors::dequant_fp8_block32;
    use std::fs::File;
    use std::io::Write;

    #[test]
    fn test_gguf_v3_mmap_roundtrip() {
        let p = std::env::temp_dir().join("volta_tc_gguf_test.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        // kv: "general.architecture" = "deepseek2"
        let k = b"general.architecture";
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // string
        let v = b"deepseek2";
        buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
        buf.extend_from_slice(v);
        // tensor: "blk.0.ffn_gate.weight", dims=[32, 2], type=MXFP4 (39), rel_off=0
        let tn = b"blk.0.ffn_gate.weight";
        buf.extend_from_slice(&(tn.len() as u64).to_le_bytes());
        buf.extend_from_slice(tn);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&(GgmlType::Mxfp4 as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&[0x5Au8; 34]); // 2 blocks of 17 bytes
        let mut f = File::create(&p).unwrap();
        f.write_all(&buf).unwrap();
        drop(f);

        let set = GgufSet::open_file(&p).unwrap();
        assert_eq!(set.tensors.len(), 1);
        let (ti, tb) = set.bytes("blk.0.ffn_gate.weight").unwrap();
        assert_eq!(ti.ggml_type, GgmlType::Mxfp4);
        assert_eq!(tb.len(), 34);
        assert_eq!(tb[0], 0x5A);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_f32_to_f8_e4m3_exact_roundtrip_all_254_values() {
        for b in 0u8..=255 {
            if (b & 0x7F) == 0x7F {
                continue; // NaN
            }
            let f = f8_e4m3_to_f32(b);
            let b2 = f32_to_f8_e4m3(f);
            assert_eq!(b2, b, "FP8 E4M3FN roundtrip mismatch for 0x{b:02x} (f={f}) -> 0x{b2:02x}");
        }
    }

    #[test]
    fn test_iq2_xxs_gpu_lut_matches_reference_dequant() {
        let lut = build_iq2_gpu_lut_bytes();
        assert_eq!(lut.len(), 7168);
        // Exhaustively verify ALL 256 × 8 = 2,048 weights from 1-bank `code32` (`0x3400 + c * 0x0320`) match [0..4096) bit-for-bit!
        for g in 0..256usize {
            let code = u32::from_le_bytes(lut[6144 + g * 4..6144 + g * 4 + 4].try_into().unwrap());
            let w0 = (code & 0x0003_0003).wrapping_mul(0x0320).wrapping_add(0x3400_3400);
            let w1 = (code & 0x000C_000C).wrapping_mul(0x00C8).wrapping_add(0x3400_3400);
            let w2 = (code & 0x0030_0030).wrapping_mul(0x0032).wrapping_add(0x3400_3400);
            let w3 = ((code >> 2) & 0x0030_0030).wrapping_mul(0x0032).wrapping_add(0x3400_3400);
            let got = [w0, w1, w2, w3];
            for p in 0..4usize {
                let want = u32::from_le_bytes(lut[g * 16 + p * 4..g * 16 + p * 4 + 4].try_into().unwrap());
                assert_eq!(got[p], want, "code32 mismatch g={g} pair={p}: got=0x{:08x} want=0x{:08x}", got[p], want);
            }
        }
        let mut blk = [0u8; 66];
        let d_f16 = f32_to_f16(0.125);
        blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
        for ib32 in 0..8usize {
            let aux0: u32 = ((ib32 * 31 + 1) & 0xFF) as u32
                | ((((ib32 * 53 + 7) & 0xFF) as u32) << 8)
                | ((((ib32 * 97 + 13) & 0xFF) as u32) << 16)
                | ((((ib32 * 131 + 29) & 0xFF) as u32) << 24);
            let scale4 = ((ib32 * 3 + 1) & 0xF) as u32;
            let aux1: u32 = ((ib32 * 17) & 0x7F) as u32
                | ((((ib32 * 29 + 5) & 0x7F) as u32) << 7)
                | ((((ib32 * 43 + 11) & 0x7F) as u32) << 14)
                | ((((ib32 * 61 + 19) & 0x7F) as u32) << 21)
                | (scale4 << 28);
            blk[2 + ib32 * 8..2 + ib32 * 8 + 4].copy_from_slice(&aux0.to_le_bytes());
            blk[2 + ib32 * 8 + 4..2 + ib32 * 8 + 8].copy_from_slice(&aux1.to_le_bytes());
        }
        let mut ref_w = [0.0f32; 256];
        dequant_iq2_xxs_row(&blk, &mut ref_w);

        // Verify pre-expanded GPU LUT (`grid/32.0` XOR `sign_mask`) * `(d * (4.0 + 8.0*scale4))` is 100% bit-exact!
        let d = f16_to_f32(d_f16);
        for ib32 in 0..8usize {
            let aux0 = u32::from_le_bytes(blk[2 + ib32 * 8..2 + ib32 * 8 + 4].try_into().unwrap());
            let aux1 = u32::from_le_bytes(blk[2 + ib32 * 8 + 4..2 + ib32 * 8 + 8].try_into().unwrap());
            let scale4 = (aux1 >> 28) as f32;
            let db_scaled = d * (4.0 + 8.0 * scale4);
            for l in 0..4usize {
                let g = ((aux0 >> (8 * l)) & 0xFF) as usize;
                let s = ((aux1 >> (7 * l)) & 0x7F) as usize;
                for pair in 0..4usize {
                    let gw = u32::from_le_bytes(lut[g * 16 + pair * 4..g * 16 + pair * 4 + 4].try_into().unwrap());
                    let sm = u32::from_le_bytes(lut[4096 + s * 16 + pair * 4..4096 + s * 16 + pair * 4 + 4].try_into().unwrap());
                    let signed = gw ^ sm;
                    let w0 = f16_to_f32((signed & 0xFFFF) as u16) * db_scaled;
                    let w1 = f16_to_f32((signed >> 16) as u16) * db_scaled;
                    let idx = ib32 * 32 + l * 8 + pair * 2;
                    assert!((w0 - ref_w[idx]).abs() < 1e-6, "idx {idx}: {w0} vs {}", ref_w[idx]);
                    assert!((w1 - ref_w[idx + 1]).abs() < 1e-6, "idx {}: {w1} vs {}", idx + 1, ref_w[idx + 1]);
                }
            }
        }
    }

    #[test]
    fn test_q8_0_to_fp8_block32_and_q6_k_dequant() {
        // Synthetic 32x64 Q8_0 matrix -> FP8 E4M3FN + UE8M0 32x32
        let (n, k) = (32usize, 64usize);
        let mut raw_q8 = vec![0u8; n * (k / 32) * 34];
        for r in 0..n {
            for b in 0..(k / 32) {
                let boff = (r * (k / 32) + b) * 34;
                let d = f32_to_f16(0.01 * ((r % 5 + 1) as f32));
                raw_q8[boff..boff + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..32 {
                    let q = (((r * 13 + b * 29 + j * 7) % 200) as i32 - 100) as i8;
                    raw_q8[boff + 2 + j] = q as u8;
                }
            }
        }
        let mut ref_f32 = vec![0.0f32; n * k];
        for r in 0..n {
            dequant_q8_0_row(&raw_q8[r * 68..(r + 1) * 68], &mut ref_f32[r * k..(r + 1) * k]);
        }
        let (w_fp8, s_e8) = convert_q8_0_to_fp8_block32(&raw_q8, n, k);
        let got_f32 = dequant_fp8_block32(&w_fp8, &s_e8, n, k);
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&a, &b) in ref_f32.iter().zip(got_f32.iter()) {
            err_sq += ((a - b) as f64).powi(2);
            ref_sq += (a as f64).powi(2);
        }
        let rel = (err_sq / ref_sq).sqrt();
        assert!(rel < 0.03, "Q8_0 -> FP8 32x32 relative RMSE too high: {rel}");

        // Q6_K single block test
        let mut q6 = [0u8; 210];
        q6[208..210].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        for i in 0..16 {
            q6[192 + i] = ((i as i8) - 8) as u8;
        }
        for i in 0..128 {
            q6[i] = ((i * 7 + 3) & 0xFF) as u8;
        }
        for i in 0..64 {
            q6[128 + i] = ((i * 11 + 5) & 0xFF) as u8;
        }
        let mut out_f16 = [0u16; 256];
        dequant_q6_k_block_f16(&q6, &mut out_f16);
        assert!(out_f16.iter().any(|&h| h != 0));
    }
}
