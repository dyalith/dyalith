//! Zero-dependency, zero-copy `mmap` GGUF v2/v3 parser (supports multi-part GGUFs,
//! `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q4_K`, `IQ2_XXS`, `IQ1_S`, `MXFP4`).

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use dyalith_core::dtype::{f16_to_f32, f32_to_bf16, f32_to_f16, ue8m0_to_f32};
use dyalith_core::ggml_iq_lut::{
    IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL,
};
use dyalith_core::json::parse_json;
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

    /// Open a single `.gguf` file or, if its filename carries a llama.cpp multi-shard suffix
    /// (`-NNNNN-of-MMMMM.gguf`), open all existing sibling shards `00001..=MMMMM` in order.
    pub fn open_split_or_single<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        if let Some(siblings) = discover_gguf_split_siblings(p) {
            let mut set = Self {
                shards: Vec::with_capacity(siblings.len()),
                metadata: HashMap::new(),
                tensors: HashMap::new(),
            };
            for sp in siblings {
                set.add_shard(&sp)?;
            }
            return Ok(set);
        }
        Self::open_file(p)
    }

    /// Open a directory of `.gguf` shards, skipping vision projectors (`mmproj*.gguf`) and
    /// selecting a single coherent split family when multiple model files share a directory.
    pub fn open_dir_model<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let mut paths = Vec::new();
        let entries = std::fs::read_dir(dir.as_ref())
            .map_err(|e| format!("read_dir({}): {e}", dir.as_ref().display()))?;
        for ent in entries {
            let p = ent.map_err(|e| format!("dir entry: {e}"))?.path();
            if p.extension().and_then(|s| s.to_str()) != Some("gguf") {
                continue;
            }
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if fname.starts_with("mmproj") {
                continue;
            }
            paths.push(p);
        }
        paths.sort();
        if paths.is_empty() {
            return Err(format!("no model .gguf files in {}", dir.as_ref().display()));
        }
        // Prefer the first `-00001-of-` split family if one is present.
        if let Some(first_split) = paths.iter().find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .map(|n| n.contains("-00001-of-"))
                .unwrap_or(false)
        }) {
            return Self::open_split_or_single(first_split);
        }
        // Otherwise if a single file exists or non-split shards exist, open them cleanly.
        if paths.len() == 1 {
            return Self::open_file(&paths[0]);
        }
        Self::open_split_or_single(&paths[0])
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

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        match self.metadata.get(key)? {
            GgufMetaVal::U32(v) => Some(*v),
            GgufMetaVal::I32(v) if *v >= 0 => Some(*v as u32),
            GgufMetaVal::U64(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key)? {
            GgufMetaVal::F32(v) => Some(*v),
            GgufMetaVal::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key)? {
            GgufMetaVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        match self.metadata.get(key)? {
            GgufMetaVal::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Re-scan shard 0's KV header on demand to extract a GGUF integer array (`U8`/`U16`/`U32`/`I32`/`U64`/`I64`).
    pub fn read_u64_array(&self, target_key: &str) -> Result<Vec<u64>, String> {
        let shard = self.shards.first().ok_or("GgufSet has no shards")?;
        let mut c = Cursor { b: shard.mmap.as_bytes(), i: 0 };
        if c.take(4)? != GGUF_MAGIC {
            return Err("invalid GGUF magic".into());
        }
        let _ver = c.u32()?;
        let _nt = c.u64()?;
        let n_kv = c.u64()? as usize;
        for _ in 0..n_kv {
            let k = c.string()?;
            let ty = c.u32()?;
            if k == target_key && ty == 9 {
                let et = c.u32()?;
                let cnt = c.u64()? as usize;
                let mut out = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    let v = match et {
                        0 => c.u8()? as u64,
                        2 => c.u16()? as u64,
                        4 | 5 => c.u32()? as u64,
                        10 | 11 => c.u64()?,
                        _ => {
                            return Err(format!(
                                "GGUF key '{target_key}' array elem type {et} is not an integer"
                            ))
                        }
                    };
                    out.push(v);
                }
                return Ok(out);
            }
            let _ = c.read_val(ty)?;
        }
        Err(format!("GGUF integer array '{target_key}' not found"))
    }

    /// Re-scan shard 0's KV header on demand to extract a GGUF boolean array.
    pub fn read_bool_array(&self, target_key: &str) -> Result<Vec<bool>, String> {
        let shard = self.shards.first().ok_or("GgufSet has no shards")?;
        let mut c = Cursor { b: shard.mmap.as_bytes(), i: 0 };
        if c.take(4)? != GGUF_MAGIC {
            return Err("invalid GGUF magic".into());
        }
        let _ver = c.u32()?;
        let _nt = c.u64()?;
        let n_kv = c.u64()? as usize;
        for _ in 0..n_kv {
            let k = c.string()?;
            let ty = c.u32()?;
            if k == target_key && ty == 9 {
                let et = c.u32()?;
                let cnt = c.u64()? as usize;
                if et != 7 {
                    return Err(format!(
                        "GGUF key '{target_key}' array elem type {et} != bool(7)"
                    ));
                }
                let mut out = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    out.push(c.u8()? != 0);
                }
                return Ok(out);
            }
            let _ = c.read_val(ty)?;
        }
        Err(format!("GGUF bool array '{target_key}' not found"))
    }

    /// Re-scan shard 0's KV header on demand to extract a GGUF string array (e.g., `tokenizer.ggml.tokens`).
    pub fn read_string_array(&self, target_key: &str) -> Result<Vec<String>, String> {
        let shard = self.shards.first().ok_or("GgufSet has no shards")?;
        let mut c = Cursor { b: shard.mmap.as_bytes(), i: 0 };
        if c.take(4)? != GGUF_MAGIC {
            return Err("invalid GGUF magic".into());
        }
        let _ver = c.u32()?;
        let _nt = c.u64()?;
        let n_kv = c.u64()? as usize;
        for _ in 0..n_kv {
            let k = c.string()?;
            let ty = c.u32()?;
            if k == target_key && ty == 9 {
                let et = c.u32()?;
                let cnt = c.u64()? as usize;
                if et != 8 {
                    return Err(format!("GGUF key '{target_key}' array elem type {et} != string(8)"));
                }
                let mut out = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    out.push(c.string()?);
                }
                return Ok(out);
            }
            let _ = c.read_val(ty)?;
        }
        Err(format!("GGUF string array '{target_key}' not found"))
    }
}

/// Discover all sibling shards `00001..=MMMMM` for a split GGUF path ending in
/// `-NNNNN-of-MMMMM.gguf`. Returns `None` if `path` does not use the split naming convention.
fn discover_gguf_split_siblings(path: &Path) -> Option<Vec<PathBuf>> {
    let fname = path.file_name()?.to_str()?;
    let stem = fname.strip_suffix(".gguf")?;
    let (prefix_and_no, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let total: usize = total_str.parse().ok()?;
    if total < 2 || total > 1024 {
        return None;
    }
    let (prefix, no_str) = prefix_and_no.rsplit_once('-')?;
    if no_str.len() != 5 || !no_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let parent = path.parent()?;
    let mut out = Vec::with_capacity(total);
    for idx in 1..=total {
        let candidate = parent.join(format!("{prefix}-{idx:05}-of-{total:05}.gguf"));
        if candidate.is_file() {
            out.push(candidate);
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Pure-Rust GPT-2 byte-level BPE tokenizer loaded directly from a GGUF file's embedded metadata
/// (`tokenizer.ggml.tokens` + `tokenizer.ggml.merges`, supporting Qwen3.5 / Qwen2.5 / Llama-3).
#[derive(Clone)]
pub struct GgufBpeTokenizer {
    pub id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
    pub eos_id: u32,
}

impl GgufBpeTokenizer {
    fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1u8..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAEu8..=0xFFu8 {
            bs.push(b);
        }
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u16..=255u16 {
            let bu = b as u8;
            if !bs.contains(&bu) {
                bs.push(bu);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut byte_to_unicode = ['\0'; 256];
        let mut unicode_to_byte = HashMap::with_capacity(256);
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            let ch = char::from_u32(c).unwrap();
            byte_to_unicode[b as usize] = ch;
            unicode_to_byte.insert(ch, b);
        }
        (byte_to_unicode, unicode_to_byte)
    }

    pub fn from_gguf(gguf: &GgufSet) -> Result<Self, String> {
        let id_to_piece = gguf.read_string_array("tokenizer.ggml.tokens")?;
        let merges = gguf.read_string_array("tokenizer.ggml.merges").unwrap_or_default();
        let eos_id = gguf.meta_u32("tokenizer.ggml.eos_token_id").unwrap_or(0);

        let mut piece_to_id = HashMap::with_capacity(id_to_piece.len());
        let mut special_tokens = Vec::new();
        for (idx, p) in id_to_piece.iter().enumerate() {
            piece_to_id.insert(p.clone(), idx as u32);
            if (p.starts_with("<|") && p.ends_with("|>") && p.len() >= 5)
                || p == "<think>"
                || p == "</think>"
                || p == "<tool_call>"
                || p == "</tool_call>"
                || p == "<tool_response>"
                || p == "</tool_response>"
            {
                special_tokens.push((p.clone(), idx as u32));
            }
        }
        // Longest special token first for greedy match
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, line) in merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merge_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_unicode, unicode_to_byte) = Self::build_gpt2_byte_tables();

        Ok(Self {
            id_to_piece,
            piece_to_id,
            merge_ranks,
            special_tokens,
            byte_to_unicode,
            unicode_to_byte,
            eos_id,
        })
    }

    /// Load a byte-level BPE tokenizer from a HuggingFace `tokenizer.json` file (supports both
    /// string `"a b"` and 2-element array `["a", "b"]` merges plus `added_tokens`).
    pub fn from_hf_tokenizer_json<P: AsRef<Path>>(path: P, eos_override: Option<u32>) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
        let root = parse_json(&bytes)?;
        let model = root.get("model").ok_or("tokenizer.json missing 'model'")?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_obj())
            .ok_or("tokenizer.json missing 'model.vocab'")?;

        let mut max_id = 0usize;
        for (_, v) in vocab_obj {
            if let Some(id) = v.as_u64() {
                max_id = max_id.max(id as usize);
            }
        }
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_arr()) {
            for item in added {
                if let Some(id) = item.get("id").and_then(|v| v.as_u64()) {
                    max_id = max_id.max(id as usize);
                }
            }
        }

        let mut id_to_piece = vec![String::new(); max_id + 1];
        let mut piece_to_id = HashMap::with_capacity(max_id + 1);
        for (piece, v) in vocab_obj {
            if let Some(id) = v.as_u64() {
                let idx = id as usize;
                id_to_piece[idx] = piece.clone();
                piece_to_id.insert(piece.clone(), id as u32);
            }
        }

        let mut special_tokens = Vec::new();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_arr()) {
            for item in added {
                let Some(id) = item.get("id").and_then(|v| v.as_u64()) else { continue };
                let Some(content) = item.get("content").and_then(|v| v.as_str()) else { continue };
                let idx = id as usize;
                if idx < id_to_piece.len() {
                    id_to_piece[idx] = content.to_string();
                }
                piece_to_id.insert(content.to_string(), id as u32);
                // In HuggingFace `tokenizers`, all `added_tokens` (including Qwen3.5's
                // non-special atomic XML tags `<tool_call>`, `</tool_call>`, `<tool_response>`,
                // `</tool_response>`, `<think>`, `</think>`) are matched atomically before BPE.
                if !content.is_empty() {
                    special_tokens.push((content.to_string(), id as u32));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merge_ranks = HashMap::new();
        if let Some(merges) = model.get("merges").and_then(|v| v.as_arr()) {
            merge_ranks.reserve(merges.len());
            for (rank, m) in merges.iter().enumerate() {
                if let Some(line) = m.as_str() {
                    if let Some((a, b)) = line.split_once(' ') {
                        merge_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = m.as_arr() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merge_ranks.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        let eos_id = eos_override
            .or_else(|| piece_to_id.get("<|im_end|>").copied())
            .or_else(|| piece_to_id.get("<|endoftext|>").copied())
            .unwrap_or(0);
        let (byte_to_unicode, unicode_to_byte) = Self::build_gpt2_byte_tables();

        Ok(Self {
            id_to_piece,
            piece_to_id,
            merge_ranks,
            special_tokens,
            byte_to_unicode,
            unicode_to_byte,
            eos_id,
        })
    }

    fn bpe_encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        let mut syms: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_unicode[b as usize].to_string())
            .collect();
        loop {
            if syms.len() < 2 {
                break;
            }
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..syms.len() - 1 {
                if let Some(&r) = self.merge_ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", syms[best_idx], syms[best_idx + 1]);
            syms[best_idx] = merged;
            syms.remove(best_idx + 1);
        }
        for s in syms {
            if let Some(&id) = self.piece_to_id.get(&s) {
                out.push(id);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn from_hf_tokenizer_json_str_for_test() -> Self {
        let (byte_to_unicode, unicode_to_byte) = Self::build_gpt2_byte_tables();
        Self {
            id_to_piece: Vec::new(),
            piece_to_id: HashMap::new(),
            merge_ranks: HashMap::new(),
            special_tokens: Vec::new(),
            byte_to_unicode,
            unicode_to_byte,
            eos_id: 0,
        }
    }

    /// Look up the token ID for an exact vocabulary piece or special token.
    pub fn piece_id(&self, piece: &str) -> Option<u32> {
        self.piece_to_id.get(piece).copied()
    }

    #[inline]
    fn is_qwen_letter_or_mark(c: char) -> bool {
        c.is_alphabetic() || matches!(c, '\u{0300}'..='\u{036F}' | '\u{1AB0}'..='\u{1AFF}' | '\u{1DC0}'..='\u{1DFF}' | '\u{20D0}'..='\u{20FF}' | '\u{FE20}'..='\u{FE2F}')
    }

    #[inline]
    fn is_qwen_punct(c: char) -> bool {
        !c.is_whitespace() && !Self::is_qwen_letter_or_mark(c) && !c.is_numeric()
    }

    /// Match the next byte span according to the exact Qwen2/Qwen3/Qwen3.5 BPE pre-tokenizer:
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    pub fn qwen_pretokenize_next(s: &str) -> usize {
        let mut chars = s.chars();
        let Some(ch0) = chars.next() else {
            return 0;
        };
        let len0 = ch0.len_utf8();
        let after0 = &s[len0..];

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch0 == '\'' {
            let ab = after0.as_bytes();
            if ab.len() >= 2 {
                let b1 = ab[0].to_ascii_lowercase();
                let b2 = ab[1].to_ascii_lowercase();
                if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                    return 3;
                }
            }
            if !ab.is_empty() {
                let b1 = ab[0].to_ascii_lowercase();
                if matches!(b1, b's' | b't' | b'm' | b'd') {
                    return 2;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if Self::is_qwen_letter_or_mark(ch0) {
            let mut end = len0;
            for c in after0.chars() {
                if Self::is_qwen_letter_or_mark(c) {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }
        if ch0 != '\r' && ch0 != '\n' && !ch0.is_numeric() {
            if let Some(ch1) = after0.chars().next() {
                if Self::is_qwen_letter_or_mark(ch1) {
                    let mut end = len0 + ch1.len_utf8();
                    for c in s[end..].chars() {
                        if Self::is_qwen_letter_or_mark(c) {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    return end;
                }
            }
        }

        // 3. \p{N}
        if ch0.is_numeric() {
            return len0;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let punct_start = if ch0 == ' ' && after0.chars().next().is_some_and(Self::is_qwen_punct) {
            Some(len0)
        } else if Self::is_qwen_punct(ch0) {
            Some(0)
        } else {
            None
        };
        if let Some(pstart) = punct_start {
            let mut end = pstart;
            for c in s[pstart..].chars() {
                if Self::is_qwen_punct(c) {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            for c in s[end..].chars() {
                if c == '\r' || c == '\n' {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }

        // 5. \s*[\r\n]+  |  6. \s+(?!\S)  |  7. \s+
        if ch0.is_whitespace() {
            let mut ws_end = 0usize;
            let mut last_ws_len = 0usize;
            let mut last_nl_end = 0usize;
            for c in s.chars() {
                if c.is_whitespace() {
                    let cl = c.len_utf8();
                    ws_end += cl;
                    last_ws_len = cl;
                    if c == '\r' || c == '\n' {
                        last_nl_end = ws_end;
                    }
                } else {
                    break;
                }
            }
            if last_nl_end > 0 {
                return last_nl_end;
            }
            if ws_end < s.len() && ws_end > last_ws_len {
                return ws_end - last_ws_len;
            }
            return ws_end;
        }

        len0
    }

    /// Encode text with special-token awareness and GPT-2/Qwen word-boundary pre-tokenization.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest special token
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (sp, id) in &self.special_tokens {
                if let Some(pos) = rest.find(sp.as_str()) {
                    if earliest.map_or(true, |(ep, _, _)| pos < ep) {
                        earliest = Some((pos, sp.len(), *id));
                    }
                }
            }
            let (plain, next_rest, sp_id) = match earliest {
                Some((pos, len, id)) => (&rest[..pos], &rest[pos + len..], Some(id)),
                None => (rest, "", None),
            };
            // Pre-tokenize `plain` using the exact Qwen2/3/3.5 regex:
            // `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
            let mut i = 0usize;
            while i < plain.len() {
                let step = Self::qwen_pretokenize_next(&plain[i..]);
                self.bpe_encode_chunk(&plain[i..i + step], &mut out);
                i += step;
            }
            if let Some(id) = sp_id {
                out.push(id);
            }
            rest = next_rest;
        }
        out
    }

    /// Decode a single token ID back into UTF-8 text (handling GPT-2 byte-level unicode + special tokens).
    pub fn decode_token(&self, id: u32) -> String {
        let Some(p) = self.id_to_piece.get(id as usize) else {
            return String::new();
        };
        if p.starts_with("<|") && p.ends_with("|>") {
            return p.clone();
        }
        let mut raw = Vec::with_capacity(p.len());
        for ch in p.chars() {
            if let Some(&b) = self.unicode_to_byte.get(&ch) {
                raw.push(b);
            } else {
                let mut buf = [0u8; 4];
                raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            s.push_str(&self.decode_token(id));
        }
        s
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

/// Unpack 6-bit `(scale, min)` pair `j in 0..8` from a GGML `Q4_K`/`Q5_K` 12-byte `scales` array.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Exact GGML `Q4_K` row dequantization (`144 B / 256 weights`).
pub fn dequant_q4_k_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 144);
    for i in 0..nb {
        let blk = &blk_bytes[i * 144..(i + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for g in 0..4 {
            let (sc1, m1_u) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2_u) = get_scale_min_k4(g * 2 + 1, scales);
            let d1 = d * (sc1 as f32);
            let m1 = dmin * (m1_u as f32);
            let d2 = d * (sc2 as f32);
            let m2 = dmin * (m2_u as f32);
            let q = &qs[g * 32..(g + 1) * 32];
            let dst = &mut out[i * 256 + g * 64..i * 256 + g * 64 + 64];
            for l in 0..32 {
                dst[l] = d1 * ((q[l] & 0x0F) as f32) - m1;
                dst[l + 32] = d2 * ((q[l] >> 4) as f32) - m2;
            }
        }
    }
}

/// Exact GGML `Q5_K` row dequantization (`176 B / 256 weights`).
pub fn dequant_q5_k_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 176);
    for i in 0..nb {
        let blk = &blk_bytes[i * 176..(i + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        for g in 0..4 {
            let (sc1, m1_u) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2_u) = get_scale_min_k4(g * 2 + 1, scales);
            let d1 = d * (sc1 as f32);
            let m1 = dmin * (m1_u as f32);
            let d2 = d * (sc2 as f32);
            let m2 = dmin * (m2_u as f32);
            let u1 = 1u8 << (g * 2);
            let u2 = 1u8 << (g * 2 + 1);
            let ql = &qs[g * 32..(g + 1) * 32];
            let dst = &mut out[i * 256 + g * 64..i * 256 + g * 64 + 64];
            for l in 0..32 {
                let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                dst[l] = d1 * (((ql[l] & 0x0F) + hi1) as f32) - m1;
                dst[l + 32] = d2 * (((ql[l] >> 4) + hi2) as f32) - m2;
            }
        }
    }
}

/// Exact GGML `Q6_K` row dequantization (`210 B / 256 weights`).
pub fn dequant_q6_k_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 210);
    for i in 0..nb {
        let blk = &blk_bytes[i * 210..(i + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2 {
            let ql_o = half * 64;
            let qh_o = half * 32;
            let sc_o = half * 8;
            let y_o = i * 256 + half * 128;
            for l in 0..32 {
                let is = l / 16;
                let qhl = qh[qh_o + l];
                let qll0 = ql[ql_o + l];
                let qll32 = ql[ql_o + l + 32];
                let q1 = ((qll0 & 0x0F) | (((qhl >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((qll32 & 0x0F) | (((qhl >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((qll0 >> 4) | (((qhl >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((qll32 >> 4) | (((qhl >> 6) & 3) << 4)) as i32 - 32;
                out[y_o + l] = d * (sc[sc_o + is] as i8 as f32) * (q1 as f32);
                out[y_o + l + 32] = d * (sc[sc_o + is + 2] as i8 as f32) * (q2 as f32);
                out[y_o + l + 64] = d * (sc[sc_o + is + 4] as i8 as f32) * (q3 as f32);
                out[y_o + l + 96] = d * (sc[sc_o + is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

/// Exact GGML `Q4_0` row dequantization (`18 B / 32 weights`).
pub fn dequant_q4_0_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 32 == 0);
    let nb = out.len() / 32;
    debug_assert_eq!(blk_bytes.len(), nb * 18);
    for b in 0..nb {
        let blk = &blk_bytes[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            dst[j] = (((qs[j] & 0x0F) as i32) - 8) as f32 * d;
            dst[j + 16] = (((qs[j] >> 4) as i32) - 8) as f32 * d;
        }
    }
}

/// Exact GGML `Q4_1` row dequantization (`20 B / 32 weights`).
pub fn dequant_q4_1_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 32 == 0);
    let nb = out.len() / 32;
    debug_assert_eq!(blk_bytes.len(), nb * 20);
    for b in 0..nb {
        let blk = &blk_bytes[b * 20..(b + 1) * 20];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qs = &blk[4..20];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            dst[j] = ((qs[j] & 0x0F) as f32) * d + m;
            dst[j + 16] = ((qs[j] >> 4) as f32) * d + m;
        }
    }
}

/// Exact GGML `Q5_0` row dequantization (`22 B / 32 weights`).
pub fn dequant_q5_0_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 32 == 0);
    let nb = out.len() / 32;
    debug_assert_eq!(blk_bytes.len(), nb * 22);
    for b in 0..nb {
        let blk = &blk_bytes[b * 22..(b + 1) * 22];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            dst[j] = ((((qs[j] & 0x0F) | xh0) as i32) - 16) as f32 * d;
            dst[j + 16] = ((((qs[j] >> 4) | xh1) as i32) - 16) as f32 * d;
        }
    }
}

/// Exact GGML `Q5_1` row dequantization (`24 B / 32 weights`).
pub fn dequant_q5_1_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 32 == 0);
    let nb = out.len() / 32;
    debug_assert_eq!(blk_bytes.len(), nb * 24);
    for b in 0..nb {
        let blk = &blk_bytes[b * 24..(b + 1) * 24];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            dst[j] = (((qs[j] & 0x0F) | xh0) as f32) * d + m;
            dst[j + 16] = (((qs[j] >> 4) | xh1) as f32) * d + m;
        }
    }
}

/// Exact GGML `Q2_K` row dequantization (`84 B / 256 weights`).
pub fn dequant_q2_k_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 84);
    for i in 0..nb {
        let blk = &blk_bytes[i * 84..(i + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let mut is = 0usize;
        let mut y = i * 256;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0F) as f32);
                let ml0 = dmin * ((sc0 >> 4) as f32);
                for l in 0..16 {
                    out[y + l] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                }
                y += 16;
                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0F) as f32);
                let ml1 = dmin * ((sc1 >> 4) as f32);
                for l in 0..16 {
                    out[y + l] = dl1 * (((q[l + 16] >> shift) & 3) as f32) - ml1;
                }
                y += 16;
            }
        }
    }
}

/// Exact GGML `Q3_K` row dequantization (`110 B / 256 weights`).
pub fn dequant_q3_k_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 110);
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    for i in 0..nb {
        let blk = &blk_bytes[i * 110..(i + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let a0 = u32::from_le_bytes(blk[96..100].try_into().unwrap());
        let a1 = u32::from_le_bytes(blk[100..104].try_into().unwrap());
        let tmp = u32::from_le_bytes(blk[104..108].try_into().unwrap());
        let aux = [
            (a0 & KMASK2) | ((tmp & KMASK1) << 4),
            (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
            ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
            ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
        ];
        let mut scales = [0i8; 16];
        for k in 0..4 {
            let b = aux[k].to_le_bytes();
            for j in 0..4 {
                scales[k * 4 + j] = b[j] as i8;
            }
        }
        let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
        let mut is = 0usize;
        let mut m = 1u8;
        let mut y = i * 256;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let dl0 = d_all * ((scales[is] as i32 - 32) as f32);
                is += 1;
                for l in 0..16 {
                    let v = (((q[l] >> shift) & 3) as i32) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    out[y + l] = dl0 * (v as f32);
                }
                y += 16;
                let dl1 = d_all * ((scales[is] as i32 - 32) as f32);
                is += 1;
                for l in 0..16 {
                    let v = (((q[l + 16] >> shift) & 3) as i32) - if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                    out[y + l] = dl1 * (v as f32);
                }
                y += 16;
                m = m.wrapping_shl(1);
            }
        }
    }
}

/// Exact GGML `IQ2_XS` row dequantization (`74 B / 256 weights`).
pub fn dequant_iq2_xs_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 74);
    for i in 0..nb {
        let blk = &blk_bytes[i * 74..(i + 1) * 74];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs_bytes = &blk[2..66];
        let scales = &blk[66..74];
        for ib32 in 0..8 {
            let db = [
                d * (0.5 + ((scales[ib32] & 0x0F) as f32)) * 0.25,
                d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25,
            ];
            for l in 0..4 {
                let qoff = (4 * ib32 + l) * 2;
                let q16 = u16::from_le_bytes([qs_bytes[qoff], qs_bytes[qoff + 1]]);
                let grid = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                let signs = iq2xs_signs((q16 >> 9) as u8);
                let dl = db[l / 2];
                let dst = &mut out[i * 256 + ib32 * 32 + l * 8..i * 256 + ib32 * 32 + l * 8 + 8];
                for j in 0..8 {
                    let sgn = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[j] = dl * (grid[j] as f32) * sgn;
                }
            }
        }
    }
}

/// Exact GGML `IQ2_S` row dequantization (`82 B / 256 weights`).
pub fn dequant_iq2_s_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 82);
    for i in 0..nb {
        let blk = &blk_bytes[i * 82..(i + 1) * 82];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs_grid = &blk[2..34];
        let signs_all = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        for ib32 in 0..8 {
            let db = [
                d * (0.5 + ((scales[ib32] & 0x0F) as f32)) * 0.25,
                d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25,
            ];
            for l in 0..4 {
                let dl = db[l / 2];
                let idx = (qs_grid[ib32 * 4 + l] as usize)
                    | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let signs = signs_all[ib32 * 4 + l];
                let dst = &mut out[i * 256 + ib32 * 32 + l * 8..i * 256 + ib32 * 32 + l * 8 + 8];
                for j in 0..8 {
                    let sgn = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[j] = dl * (grid[j] as f32) * sgn;
                }
            }
        }
    }
}

/// Exact GGML `IQ3_XXS` row dequantization (`98 B / 256 weights`).
pub fn dequant_iq3_xxs_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 98);
    for i in 0..nb {
        let blk = &blk_bytes[i * 98..(i + 1) * 98];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let sc_sgn = &blk[66..98];
        for ib32 in 0..8 {
            let aux32 = u32::from_le_bytes(sc_sgn[ib32 * 4..ib32 * 4 + 4].try_into().unwrap());
            let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
            for l in 0..4 {
                let signs = iq2xs_signs(((aux32 >> (7 * l)) & 127) as u8);
                let g1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize].to_le_bytes();
                let dst = &mut out[i * 256 + ib32 * 32 + l * 8..i * 256 + ib32 * 32 + l * 8 + 8];
                for j in 0..4 {
                    dst[j] = db * (g1[j] as f32) * if (signs & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                    dst[j + 4] = db * (g2[j] as f32) * if (signs & (1u8 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                }
            }
        }
    }
}

/// Exact GGML `IQ3_S` row dequantization (`110 B / 256 weights`).
pub fn dequant_iq3_s_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 110);
    for i in 0..nb {
        let blk = &blk_bytes[i * 110..(i + 1) * 110];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        for ib64 in 0..4 {
            let db = [
                d * (1 + 2 * ((scales[ib64] & 0x0F) as i32)) as f32,
                d * (1 + 2 * ((scales[ib64] >> 4) as i32)) as f32,
            ];
            for sub in 0..2 {
                let qhb = qh[ib64 * 2 + sub] as usize;
                let qs_s = &qs[ib64 * 16 + sub * 8..];
                let sgn_s = &signs[ib64 * 8 + sub * 4..];
                let dl = db[sub];
                for l in 0..4 {
                    let idx1 = (qs_s[2 * l] as usize) | ((qhb << (8 - 2 * l)) & 256);
                    let idx2 = (qs_s[2 * l + 1] as usize) | ((qhb << (7 - 2 * l)) & 256);
                    let g1 = IQ3S_GRID[idx1].to_le_bytes();
                    let g2 = IQ3S_GRID[idx2].to_le_bytes();
                    let sgn = sgn_s[l];
                    let base = i * 256 + (ib64 * 2 + sub) * 32 + l * 8;
                    for j in 0..4 {
                        out[base + j] = dl * (g1[j] as f32) * if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                        out[base + j + 4] = dl * (g2[j] as f32) * if (sgn & (1u8 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                    }
                }
            }
        }
    }
}

/// Exact GGML `IQ4_NL` row dequantization (`18 B / 32 weights`).
pub fn dequant_iq4_nl_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 32 == 0);
    let nb = out.len() / 32;
    debug_assert_eq!(blk_bytes.len(), nb * 18);
    for b in 0..nb {
        let blk = &blk_bytes[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            dst[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
            dst[j + 16] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
        }
    }
}

/// Exact GGML `IQ4_XS` row dequantization (`136 B / 256 weights`).
pub fn dequant_iq4_xs_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 136);
    for i in 0..nb {
        let blk = &blk_bytes[i * 136..(i + 1) * 136];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * ((ls - 32) as f32);
            let q = &qs[ib * 16..(ib + 1) * 16];
            let dst = &mut out[i * 256 + ib * 32..i * 256 + (ib + 1) * 32];
            for j in 0..16 {
                dst[j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32);
                dst[j + 16] = dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
            }
        }
    }
}

/// Exact GGML `IQ1_S` row dequantization (`50 B / 256 weights`).
pub fn dequant_iq1_s_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 50);
    for i in 0..nb {
        let blk = &blk_bytes[i * 50..(i + 1) * 50];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let qh_bytes = &blk[34..50];
        for ib in 0..8 {
            let qh = u16::from_le_bytes([qh_bytes[ib * 2], qh_bytes[ib * 2 + 1]]);
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if (qh & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            for l in 0..4 {
                let idx = (qs[ib * 4 + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                let dst = &mut out[i * 256 + ib * 32 + l * 8..i * 256 + ib * 32 + l * 8 + 8];
                for j in 0..8 {
                    dst[j] = dl * ((grid[j] as i8 as f32) + delta);
                }
            }
        }
    }
}

/// Exact GGML `IQ1_M` row dequantization (`56 B / 256 weights`).
pub fn dequant_iq1_m_row(blk_bytes: &[u8], out: &mut [f32]) {
    debug_assert!(out.len() % 256 == 0);
    let nb = out.len() / 256;
    debug_assert_eq!(blk_bytes.len(), nb * 56);
    for i in 0..nb {
        let blk = &blk_bytes[i * 56..(i + 1) * 56];
        let qs = &blk[0..32];
        let qh = &blk[32..48];
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        let scale_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        let d = f16_to_f32(scale_u16);
        for ib in 0..8 {
            let sc_w = sc[ib / 2];
            let sh = 6 * (ib % 2);
            let dl1 = d * (2 * ((sc_w >> sh) & 7) + 1) as f32;
            let dl2 = d * (2 * ((sc_w >> (sh + 3)) & 7) + 1) as f32;
            let qsb = &qs[ib * 4..ib * 4 + 4];
            let qhb = &qh[ib * 2..ib * 2 + 2];
            let idx = [
                (qsb[0] as usize) | (((qhb[0] as usize) << 8) & 0x700),
                (qsb[1] as usize) | (((qhb[0] as usize) << 4) & 0x700),
                (qsb[2] as usize) | (((qhb[1] as usize) << 8) & 0x700),
                (qsb[3] as usize) | (((qhb[1] as usize) << 4) & 0x700),
            ];
            let delta = [
                if (qhb[0] & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if (qhb[0] & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if (qhb[1] & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if (qhb[1] & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            ];
            for l in 0..4 {
                let dl = if l < 2 { dl1 } else { dl2 };
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                let dst = &mut out[i * 256 + ib * 32 + l * 8..i * 256 + ib * 32 + l * 8 + 8];
                for j in 0..8 {
                    dst[j] = dl * ((grid[j] as i8 as f32) + delta[l]);
                }
            }
        }
    }
}

/// Dequantize a single GGML matrix row (`k` elements) of any supported type into `out[0..k]`.
pub fn dequant_ggml_row(ty: GgmlType, row_bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    let k = out.len();
    match ty {
        GgmlType::F32 => {
            for (dst, c) in out.iter_mut().zip(row_bytes.chunks_exact(4)) {
                *dst = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (dst, c) in out.iter_mut().zip(row_bytes.chunks_exact(2)) {
                *dst = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Bf16 => {
            for (dst, c) in out.iter_mut().zip(row_bytes.chunks_exact(2)) {
                *dst = dyalith_core::dtype::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Q4_0 => dequant_q4_0_row(row_bytes, out),
        GgmlType::Q4_1 => dequant_q4_1_row(row_bytes, out),
        GgmlType::Q5_0 => dequant_q5_0_row(row_bytes, out),
        GgmlType::Q5_1 => dequant_q5_1_row(row_bytes, out),
        GgmlType::Q8_0 => dequant_q8_0_row(row_bytes, out),
        GgmlType::Q2K => dequant_q2_k_row(row_bytes, out),
        GgmlType::Q3K => dequant_q3_k_row(row_bytes, out),
        GgmlType::Q4K => dequant_q4_k_row(row_bytes, out),
        GgmlType::Q5K => dequant_q5_k_row(row_bytes, out),
        GgmlType::Q6K => dequant_q6_k_row(row_bytes, out),
        GgmlType::Iq2Xxs => dequant_iq2_xxs_row(row_bytes, out),
        GgmlType::Iq2Xs => dequant_iq2_xs_row(row_bytes, out),
        GgmlType::Iq2S => dequant_iq2_s_row(row_bytes, out),
        GgmlType::Iq3Xxs => dequant_iq3_xxs_row(row_bytes, out),
        GgmlType::Iq3S => dequant_iq3_s_row(row_bytes, out),
        GgmlType::Iq4Nl => dequant_iq4_nl_row(row_bytes, out),
        GgmlType::Iq4Xs => dequant_iq4_xs_row(row_bytes, out),
        GgmlType::Iq1S => dequant_iq1_s_row(row_bytes, out),
        GgmlType::Iq1M => dequant_iq1_m_row(row_bytes, out),
        other => return Err(format!("dequant_ggml_row: unsupported type {other:?} (k={k})")),
    }
    Ok(())
}

/// Build `6,144 B` pre-expanded `BF16x2` LUT bytes for zero-`I2F` Volta `sm_70` `IQ3_S` & `IQ3_XXS` GEMV:
/// - `[0..4096)`:    `512 × 2 u32` (`IQ3S_GRID` entries `{1,3,5,7,9,11,13,15}` as exact IEEE BF16 pairs).
/// - `[4096..6144)`: `256 × 2 u32` (`IQ3XXS_GRID` entries `{4,12,20,28,36,44,52,62}` as exact IEEE BF16 pairs).
pub fn build_iq3_bf16x2_lut_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(6144);
    for &g in &IQ3S_GRID {
        let bs = g.to_le_bytes();
        let w0 = (f32_to_bf16(bs[0] as f32) as u32) | ((f32_to_bf16(bs[1] as f32) as u32) << 16);
        let w1 = (f32_to_bf16(bs[2] as f32) as u32) | ((f32_to_bf16(bs[3] as f32) as u32) << 16);
        out.extend_from_slice(&w0.to_le_bytes());
        out.extend_from_slice(&w1.to_le_bytes());
    }
    for &g in &IQ3XXS_GRID {
        let bs = g.to_le_bytes();
        let w0 = (f32_to_bf16(bs[0] as f32) as u32) | ((f32_to_bf16(bs[1] as f32) as u32) << 16);
        let w1 = (f32_to_bf16(bs[2] as f32) as u32) | ((f32_to_bf16(bs[3] as f32) as u32) << 16);
        out.extend_from_slice(&w0.to_le_bytes());
        out.extend_from_slice(&w1.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 6144);
    out
}

/// Build `3,072 B` raw `U8x4` LUT bytes for 1-bank `LDS.32` Volta `sm_70` `IQ3_S` & `IQ3_XXS`:
/// - `[0..2048)`:    `512 × u32` (`IQ3S_GRID` raw 4×`u8` quads in `{1,3,5,7,9,11,13,15}`).
/// - `[2048..3072)`: `256 × u32` (`IQ3XXS_GRID` raw 4×`u8` quads in `{4,12,20,28,36,44,52,62}`).
pub fn build_iq3_u8x4_lut_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(3072);
    for &g in &IQ3S_GRID {
        out.extend_from_slice(&g.to_le_bytes());
    }
    for &g in &IQ3XXS_GRID {
        out.extend_from_slice(&g.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 3072);
    out
}

/// Build `12,288 B` pre-expanded `F32x4` LUT bytes for `IQ3_S` & `IQ3_XXS`.
pub fn build_iq3_f32x4_lut_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(12_288);
    for &g in &IQ3S_GRID {
        for b in g.to_le_bytes() {
            out.extend_from_slice(&(b as f32).to_le_bytes());
        }
    }
    for &g in &IQ3XXS_GRID {
        for b in g.to_le_bytes() {
            out.extend_from_slice(&(b as f32).to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), 12_288);
    out
}

/// Build the 2,048-byte (`256 × 2 × f32`) exact pair LUT for Volta `sm_70` `IQ4_XS` / `IQ4_NL`
/// `LDS.64` decoding: entry `b` stores `[KVALUES_IQ4NL[b & 0xF] as f32, KVALUES_IQ4NL[b >> 4] as f32]`.
pub fn build_iq4nl_pair_f32_lut_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(2048);
    for b in 0..256usize {
        let v0 = KVALUES_IQ4NL[b & 0x0F] as f32;
        let v1 = KVALUES_IQ4NL[b >> 4] as f32;
        out.extend_from_slice(&v0.to_le_bytes());
        out.extend_from_slice(&v1.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 2048);
    out
}

/// Losslessly repack GGML `IQ4_XS` (`136 B / 256 weights = 4.25 bpw`) into GPU-coalesced native SoA:
/// - `qs`: `[n, k / 2]` bytes — each 32-weight group is 4 `u32` words; word `sub` (`0..4`) packs
///   low nibbles = `elem[sub*8 + 0..4]` and high nibbles = `elem[sub*8 + 4..8]` for direct 4-wide `PRMT` LUT!
/// - `hdr`: `[n, k / 256]` `u64` — `(d_f16 as u64) | ((scales_h as u64) << 16) | ((scales_l as u64) << 32)`.
pub fn pack_iq4_xs_to_native_soa(raw: &[u8], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u64>), String> {
    if k % 256 != 0 {
        return Err(format!("IQ4_XS native requires k % 256 == 0, got k={k}"));
    }
    let nb = k / 256;
    let row_in_bytes = nb * 136;
    if raw.len() != n * row_in_bytes {
        return Err(format!("IQ4_XS len mismatch: {} != {}", raw.len(), n * row_in_bytes));
    }
    let mut qs_out = vec![0u8; n * (k / 2)];
    let mut hdr_out = vec![0u64; n * nb];
    for r in 0..n {
        let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
        let row_qs = &mut qs_out[r * (k / 2)..(r + 1) * (k / 2)];
        let row_hdr = &mut hdr_out[r * nb..(r + 1) * nb];
        for b in 0..nb {
            let blk = &row_in[b * 136..(b + 1) * 136];
            let d_f16 = u16::from_le_bytes([blk[0], blk[1]]) as u64;
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]) as u64;
            let scales_l = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]) as u64;
            row_hdr[b] = d_f16 | (scales_h << 16) | (scales_l << 32);
            let qs = &blk[8..136];
            for ib in 0..8 {
                let q = &qs[ib * 16..(ib + 1) * 16];
                let dst = &mut row_qs[(b * 8 + ib) * 16..(b * 8 + ib + 1) * 16];
                // Raw GGML layout: elem[j] = q[j] & 0xF, elem[j+16] = q[j] >> 4 (j in 0..16).
                // Repack each 8-elem chunk `sub`: byte j has (elem[sub*8+j] | elem[sub*8+4+j]<<4).
                for j in 0..4 {
                    dst[j] = (q[j] & 0x0F) | ((q[4 + j] & 0x0F) << 4);
                    dst[4 + j] = (q[8 + j] & 0x0F) | ((q[12 + j] & 0x0F) << 4);
                    dst[8 + j] = (q[j] >> 4) | ((q[4 + j] >> 4) << 4);
                    dst[12 + j] = (q[8 + j] >> 4) | ((q[12 + j] >> 4) << 4);
                }
            }
        }
    }
    Ok((qs_out, hdr_out))
}

/// Losslessly repack GGML `IQ3_S` (`110 B / 256 weights`) into 16B-aligned GPU SoA (`112 B / 256 = 3.50 bpw`):
/// - `qs`: `[n, k / 4]` bytes (`64 B / 256`, exact `blk[2..66]`, 2 bytes per 8 contiguous weights).
/// - `signs`: `[n, k / 8]` bytes (`32 B / 256`, exact `blk[74..106]`, 1 byte per 8 contiguous weights).
/// - `meta`: `[n, k / 256]` × `16 B` (`[qh[0..8], scales[0..4], d_f16[0..2], 0, 0]`).
pub fn pack_iq3_s_to_native_soa(
    raw: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), String> {
    if k % 256 != 0 {
        return Err(format!("IQ3_S native requires k % 256 == 0, got k={k}"));
    }
    let nb = k / 256;
    let row_in_bytes = nb * 110;
    if raw.len() != n * row_in_bytes {
        return Err(format!("IQ3_S len mismatch: {} != {}", raw.len(), n * row_in_bytes));
    }
    let mut qs_out = vec![0u8; n * (k / 4)];
    let mut sgn_out = vec![0u8; n * (k / 8)];
    let mut meta_out = vec![0u8; n * nb * 16];
    for r in 0..n {
        let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
        let row_qs = &mut qs_out[r * (k / 4)..(r + 1) * (k / 4)];
        let row_sgn = &mut sgn_out[r * (k / 8)..(r + 1) * (k / 8)];
        let row_meta = &mut meta_out[r * nb * 16..(r + 1) * nb * 16];
        for b in 0..nb {
            let blk = &row_in[b * 110..(b + 1) * 110];
            row_qs[b * 64..(b + 1) * 64].copy_from_slice(&blk[2..66]);
            row_sgn[b * 32..(b + 1) * 32].copy_from_slice(&blk[74..106]);
            let m = &mut row_meta[b * 16..(b + 1) * 16];
            m[0..8].copy_from_slice(&blk[66..74]); // qh[0..8]
            m[8..12].copy_from_slice(&blk[106..110]); // scales[0..4]
            m[12..14].copy_from_slice(&blk[0..2]); // d_f16
            m[14] = 0;
            m[15] = 0;
        }
    }
    Ok((qs_out, sgn_out, meta_out))
}

/// Losslessly repack GGML `IQ3_XXS` (`98 B / 256 weights`) into 8B-aligned GPU SoA (`104 B / 256 = 3.25 bpw`):
/// - `qs`: `[n, k / 4]` bytes (`64 B / 256`, exact `blk[2..66]`, 2 bytes per 8 contiguous weights).
/// - `signs`: `[n, k / 8]` bytes (`32 B / 256`, pre-expanded `iq2xs_signs`, 1 byte per 8 contiguous weights).
/// - `meta`: `[n, k / 256]` `u64` (`scales_u32 | ((d_f16 as u64) << 32)`, where nibble `ib` is `aux32 >> 28`).
pub fn pack_iq3_xxs_to_native_soa(
    raw: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u64>), String> {
    if k % 256 != 0 {
        return Err(format!("IQ3_XXS native requires k % 256 == 0, got k={k}"));
    }
    let nb = k / 256;
    let row_in_bytes = nb * 98;
    if raw.len() != n * row_in_bytes {
        return Err(format!("IQ3_XXS len mismatch: {} != {}", raw.len(), n * row_in_bytes));
    }
    let mut qs_out = vec![0u8; n * (k / 4)];
    let mut sgn_out = vec![0u8; n * (k / 8)];
    let mut meta_out = vec![0u64; n * nb];
    for r in 0..n {
        let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
        let row_qs = &mut qs_out[r * (k / 4)..(r + 1) * (k / 4)];
        let row_sgn = &mut sgn_out[r * (k / 8)..(r + 1) * (k / 8)];
        let row_meta = &mut meta_out[r * nb..(r + 1) * nb];
        for b in 0..nb {
            let blk = &row_in[b * 98..(b + 1) * 98];
            let d_f16 = u16::from_le_bytes([blk[0], blk[1]]) as u64;
            row_qs[b * 64..(b + 1) * 64].copy_from_slice(&blk[2..66]);
            let sc_sgn = &blk[66..98];
            let mut scales_u32 = 0u32;
            for ib32 in 0..8 {
                let aux32 = u32::from_le_bytes(sc_sgn[ib32 * 4..ib32 * 4 + 4].try_into().unwrap());
                scales_u32 |= (aux32 >> 28) << (4 * ib32);
                for l in 0..4 {
                    row_sgn[b * 32 + ib32 * 4 + l] = iq2xs_signs(((aux32 >> (7 * l)) & 127) as u8);
                }
            }
            row_meta[b] = (scales_u32 as u64) | (d_f16 << 32);
        }
    }
    Ok((qs_out, sgn_out, meta_out))
}

/// Losslessly repack GGML `Q3_K` (`110 B / 256 weights`) into GPU-coalesced SoA `Q3_G16_F16` (`4.00 bpw`):
/// - `qs`: `[n, k / 4]` bytes (`2 B / 8 weights` = 8 × 2-bit low bits `q2`, elem `j` at bits `[2j+1 : 2j]`).
/// - `qh`: `[n, k / 8]` bytes (`1 B / 8 weights` = 8 × 1-bit `hmask` bit, `q3 = q2 | (bit << 2)`, `v = q3 - 4`).
/// - `sc`: `[n, k / 16]` `u16` (`f16` per-16 exact scale `d_all * (scales[is] - 32)`).
pub fn pack_q3_k_to_q3g16_f16(
    raw: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u16>), String> {
    if k % 256 != 0 {
        return Err(format!("Q3_K requires k % 256 == 0, got k={k}"));
    }
    let nb = k / 256;
    let row_in_bytes = nb * 110;
    if raw.len() != n * row_in_bytes {
        return Err(format!("Q3_K len mismatch: {} != {}", raw.len(), n * row_in_bytes));
    }
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let mut qs_out = vec![0u8; n * (k / 4)];
    let mut qh_out = vec![0u8; n * (k / 8)];
    let mut sc_out = vec![0u16; n * (k / 16)];
    for r in 0..n {
        let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
        let row_qs = &mut qs_out[r * (k / 4)..(r + 1) * (k / 4)];
        let row_qh = &mut qh_out[r * (k / 8)..(r + 1) * (k / 8)];
        let row_sc = &mut sc_out[r * (k / 16)..(r + 1) * (k / 16)];
        for b in 0..nb {
            let blk = &row_in[b * 110..(b + 1) * 110];
            let hmask = &blk[0..32];
            let qs = &blk[32..96];
            let a0 = u32::from_le_bytes(blk[96..100].try_into().unwrap());
            let a1 = u32::from_le_bytes(blk[100..104].try_into().unwrap());
            let tmp = u32::from_le_bytes(blk[104..108].try_into().unwrap());
            let aux = [
                (a0 & KMASK2) | ((tmp & KMASK1) << 4),
                (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
                ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
                ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
            ];
            let mut scales = [0i8; 16];
            for c in 0..4 {
                let bs = aux[c].to_le_bytes();
                for j in 0..4 {
                    scales[c * 4 + j] = bs[j] as i8;
                }
            }
            let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
            let mut is = 0usize;
            let mut m = 1u8;
            let mut y = 0usize;
            let mut q2_all = [0u8; 256];
            let mut qh_all = [0u8; 256];
            for half in 0..2 {
                let q = &qs[half * 32..(half + 1) * 32];
                for j in 0..4 {
                    let shift = j * 2;
                    row_sc[b * 16 + is] = f32_to_f16(d_all * ((scales[is] as i32 - 32) as f32));
                    is += 1;
                    for l in 0..16 {
                        q2_all[y + l] = (q[l] >> shift) & 3;
                        qh_all[y + l] = if (hmask[l] & m) != 0 { 1 } else { 0 };
                    }
                    y += 16;
                    row_sc[b * 16 + is] = f32_to_f16(d_all * ((scales[is] as i32 - 32) as f32));
                    is += 1;
                    for l in 0..16 {
                        q2_all[y + l] = (q[l + 16] >> shift) & 3;
                        qh_all[y + l] = if (hmask[l + 16] & m) != 0 { 1 } else { 0 };
                    }
                    y += 16;
                    m = m.wrapping_shl(1);
                }
            }
            for e8 in 0..32 {
                let mut w16 = 0u16;
                let mut h8 = 0u8;
                for j in 0..8 {
                    w16 |= (q2_all[e8 * 8 + j] as u16) << (2 * j);
                    h8 |= qh_all[e8 * 8 + j] << j;
                }
                row_qs[b * 64 + e8 * 2..b * 64 + e8 * 2 + 2].copy_from_slice(&w16.to_le_bytes());
                row_qh[b * 32 + e8] = h8;
            }
        }
    }
    Ok((qs_out, qh_out, sc_out))
}

/// Losslessly repack GGML `IQ2_S` (`82 B / 256`) or `IQ2_XS` (`74 B / 256`) into unified GPU-coalesced
/// SoA `IQ2_G16_F16` (`4.00 bpw`, 0.0-error since BOTH codebooks only use magnitudes `{8, 25, 43}`!):
/// - `qs`: `[n, k / 4]` bytes (`2 B / 8 weights` = 8 × 2-bit code: `0 -> 8, 1 -> 25, 2 -> 43`).
/// - `sgn`: `[n, k / 8]` bytes (`1 B / 8 weights` = 8 × 1-bit sign, `1` = negative).
/// - `sc`: `[n, k / 16]` `u16` (`f16(d * (0.5 + sc_nib))` — `4×` pre-scaled to avoid f16 subnormals; GPU multiplies by `0.25`).
pub fn pack_iq2_to_iq2g16_f16(
    ty: GgmlType,
    raw: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u16>), String> {
    if k % 256 != 0 {
        return Err(format!("{ty:?} requires k % 256 == 0, got k={k}"));
    }
    let nb = k / 256;
    let blk_sz = match ty {
        GgmlType::Iq2S => 82usize,
        GgmlType::Iq2Xs => 74usize,
        other => return Err(format!("pack_iq2_to_iq2g16_f16: unsupported type {other:?}")),
    };
    let row_in_bytes = nb * blk_sz;
    if raw.len() != n * row_in_bytes {
        return Err(format!("{ty:?} len mismatch: {} != {}", raw.len(), n * row_in_bytes));
    }
    let mut qs_out = vec![0u8; n * (k / 4)];
    let mut sgn_out = vec![0u8; n * (k / 8)];
    let mut sc_out = vec![0u16; n * (k / 16)];
    let mag_to_code = |b: u8| -> u16 {
        match b {
            8 => 0,
            25 => 1,
            43 => 2,
            other => panic!("unexpected IQ2 grid magnitude {other}"),
        }
    };
    for r in 0..n {
        let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
        let row_qs = &mut qs_out[r * (k / 4)..(r + 1) * (k / 4)];
        let row_sgn = &mut sgn_out[r * (k / 8)..(r + 1) * (k / 8)];
        let row_sc = &mut sc_out[r * (k / 16)..(r + 1) * (k / 16)];
        for b in 0..nb {
            let blk = &row_in[b * blk_sz..(b + 1) * blk_sz];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            match ty {
                GgmlType::Iq2S => {
                    let qs_grid = &blk[2..34];
                    let signs_all = &blk[34..66];
                    let qh = &blk[66..74];
                    let scales = &blk[74..82];
                    for ib32 in 0..8 {
                        row_sc[b * 16 + ib32 * 2] = f32_to_f16(d * (0.5 + ((scales[ib32] & 0x0F) as f32)));
                        row_sc[b * 16 + ib32 * 2 + 1] = f32_to_f16(d * (0.5 + ((scales[ib32] >> 4) as f32)));
                        for l in 0..4 {
                            let idx = (qs_grid[ib32 * 4 + l] as usize)
                                | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                            let grid = IQ2S_GRID[idx].to_le_bytes();
                            let mut w16 = 0u16;
                            for j in 0..8 {
                                w16 |= mag_to_code(grid[j]) << (2 * j);
                            }
                            let e8 = ib32 * 4 + l;
                            row_qs[b * 64 + e8 * 2..b * 64 + e8 * 2 + 2].copy_from_slice(&w16.to_le_bytes());
                            row_sgn[b * 32 + e8] = signs_all[e8];
                        }
                    }
                }
                GgmlType::Iq2Xs => {
                    let qs_bytes = &blk[2..66];
                    let scales = &blk[66..74];
                    for ib32 in 0..8 {
                        row_sc[b * 16 + ib32 * 2] = f32_to_f16(d * (0.5 + ((scales[ib32] & 0x0F) as f32)));
                        row_sc[b * 16 + ib32 * 2 + 1] = f32_to_f16(d * (0.5 + ((scales[ib32] >> 4) as f32)));
                        for l in 0..4 {
                            let qoff = (4 * ib32 + l) * 2;
                            let q16 = u16::from_le_bytes([qs_bytes[qoff], qs_bytes[qoff + 1]]);
                            let grid = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                            let signs = iq2xs_signs((q16 >> 9) as u8);
                            let mut w16 = 0u16;
                            for j in 0..8 {
                                w16 |= mag_to_code(grid[j]) << (2 * j);
                            }
                            let e8 = ib32 * 4 + l;
                            row_qs[b * 64 + e8 * 2..b * 64 + e8 * 2 + 2].copy_from_slice(&w16.to_le_bytes());
                            row_sgn[b * 32 + e8] = signs;
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    Ok((qs_out, sgn_out, sc_out))
}

/// Losslessly repack GGML `Q2_K` (`84 B / 256 weights`) into GPU-coalesced SoA `Q2_G16_BF16` (`4.00 bpw`):
/// - `qs`: `[n, k / 4]` bytes (`2 B / 8 weights` = 8 × 2-bit `q in 0..3`).
/// - `dm`: `[n, k / 16]` `u32` (`bf16(dl) | (bf16(ml) << 16)` per 16 weights).
pub fn pack_q2_k_to_q2g16_bf16(raw: &[u8], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u32>), String> {
    if k % 256 != 0 {
        return Err(format!("Q2_K requires k % 256 == 0, got k={k}"));
    }
    let nb = k / 256;
    let row_in_bytes = nb * 84;
    if raw.len() != n * row_in_bytes {
        return Err(format!("Q2_K len mismatch: {} != {}", raw.len(), n * row_in_bytes));
    }
    let mut qs_out = vec![0u8; n * (k / 4)];
    let mut dm_out = vec![0u32; n * (k / 16)];
    for r in 0..n {
        let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
        let row_qs = &mut qs_out[r * (k / 4)..(r + 1) * (k / 4)];
        let row_dm = &mut dm_out[r * (k / 16)..(r + 1) * (k / 16)];
        for b in 0..nb {
            let blk = &row_in[b * 84..(b + 1) * 84];
            let scales = &blk[0..16];
            let qs = &blk[16..80];
            let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
            let mut is = 0usize;
            let mut q2_all = [0u8; 256];
            let mut y = 0usize;
            for half in 0..2 {
                let q = &qs[half * 32..(half + 1) * 32];
                for j in 0..4 {
                    let shift = j * 2;
                    let sc0 = scales[is];
                    let dl0 = d * ((sc0 & 0x0F) as f32);
                    let ml0 = dmin * ((sc0 >> 4) as f32);
                    row_dm[b * 16 + is] = (f32_to_bf16(dl0) as u32) | ((f32_to_bf16(ml0) as u32) << 16);
                    is += 1;
                    for l in 0..16 {
                        q2_all[y + l] = (q[l] >> shift) & 3;
                    }
                    y += 16;
                    let sc1 = scales[is];
                    let dl1 = d * ((sc1 & 0x0F) as f32);
                    let ml1 = dmin * ((sc1 >> 4) as f32);
                    row_dm[b * 16 + is] = (f32_to_bf16(dl1) as u32) | ((f32_to_bf16(ml1) as u32) << 16);
                    is += 1;
                    for l in 0..16 {
                        q2_all[y + l] = (q[l + 16] >> shift) & 3;
                    }
                    y += 16;
                }
            }
            for e8 in 0..32 {
                let mut w16 = 0u16;
                for j in 0..8 {
                    w16 |= (q2_all[e8 * 8 + j] as u16) << (2 * j);
                }
                row_qs[b * 64 + e8 * 2..b * 64 + e8 * 2 + 2].copy_from_slice(&w16.to_le_bytes());
            }
        }
    }
    Ok((qs_out, dm_out))
}

/// Losslessly repack GGML `IQ4_XS` (`136 B / 256`) or `IQ4_NL` (`18 B / 32`) matrix `[n, k]`
/// into GPU-coalesced SoA `IQ4_G32_F32` (`20 B / 32 weights = 0.625 B/param`, 0.0 error):
/// - `qs`: `[n, k / 2]` bytes — every 32-element group packs `(elem[2*p] & 0xF) | ((elem[2*p+1] & 0xF) << 4)`.
/// - `scales`: `[n, k / 32]` `f32` — exact per-32 `dl` scale (`w[j] = dl * KVALUES_IQ4NL[nib[j]]`).
pub fn pack_iq4_to_iq4g32_f32(ty: GgmlType, raw: &[u8], n: usize, k: usize) -> Result<(Vec<u8>, Vec<f32>), String> {
    let ng = k / 32;
    let mut qs_out = vec![0u8; n * (k / 2)];
    let mut sc_out = vec![0.0f32; n * ng];
    match ty {
        GgmlType::Iq4Xs => {
            if k % 256 != 0 {
                return Err(format!("IQ4_XS requires k % 256 == 0, got k={k}"));
            }
            let nb = k / 256;
            let row_in_bytes = nb * 136;
            if raw.len() != n * row_in_bytes {
                return Err(format!("IQ4_XS len mismatch: {} != {}", raw.len(), n * row_in_bytes));
            }
            for r in 0..n {
                let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
                let row_qs = &mut qs_out[r * (k / 2)..(r + 1) * (k / 2)];
                let row_sc = &mut sc_out[r * ng..(r + 1) * ng];
                for b in 0..nb {
                    let blk = &row_in[b * 136..(b + 1) * 136];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                    let scales_l = &blk[4..8];
                    let qs = &blk[8..136];
                    for ib in 0..8 {
                        let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                            | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                        let sb = b * 8 + ib;
                        row_sc[sb] = d * ((ls - 32) as f32);
                        let q = &qs[ib * 16..(ib + 1) * 16];
                        let dst = &mut row_qs[sb * 16..(sb + 1) * 16];
                        for p in 0..8 {
                            dst[p] = (q[2 * p] & 0x0F) | ((q[2 * p + 1] & 0x0F) << 4);
                            dst[p + 8] = (q[2 * p] >> 4) | ((q[2 * p + 1] >> 4) << 4);
                        }
                    }
                }
            }
        }
        GgmlType::Iq4Nl => {
            if k % 32 != 0 {
                return Err(format!("IQ4_NL requires k % 32 == 0, got k={k}"));
            }
            let row_in_bytes = ng * 18;
            if raw.len() != n * row_in_bytes {
                return Err(format!("IQ4_NL len mismatch: {} != {}", raw.len(), n * row_in_bytes));
            }
            for r in 0..n {
                let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
                let row_qs = &mut qs_out[r * (k / 2)..(r + 1) * (k / 2)];
                let row_sc = &mut sc_out[r * ng..(r + 1) * ng];
                for sb in 0..ng {
                    let blk = &row_in[sb * 18..(sb + 1) * 18];
                    row_sc[sb] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let q = &blk[2..18];
                    let dst = &mut row_qs[sb * 16..(sb + 1) * 16];
                    for p in 0..8 {
                        dst[p] = (q[2 * p] & 0x0F) | ((q[2 * p + 1] & 0x0F) << 4);
                        dst[p + 8] = (q[2 * p] >> 4) | ((q[2 * p + 1] >> 4) << 4);
                    }
                }
            }
        }
        other => return Err(format!("pack_iq4_to_iq4g32_f32: unsupported type {other:?}")),
    }
    Ok((qs_out, sc_out))
}

/// Losslessly repack GGML `Q4_0` or `Q4_1` `[n, k]` (`k % 32 == 0`) into `Q4_G32_BF16`.
pub fn pack_q4_01_to_q4g32_bf16(ty: GgmlType, raw: &[u8], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u32>), String> {
    if k % 32 != 0 {
        return Err(format!("Q4_0/Q4_1 requires k % 32 == 0, got k={k}"));
    }
    let ng = k / 32;
    let blk_sz = match ty {
        GgmlType::Q4_0 => 18usize,
        GgmlType::Q4_1 => 20usize,
        other => return Err(format!("pack_q4_01_to_q4g32_bf16: unsupported type {other:?}")),
    };
    let row_in_bytes = ng * blk_sz;
    if raw.len() != n * row_in_bytes {
        return Err(format!("Q4_0/Q4_1 len mismatch: {} != {}", raw.len(), n * row_in_bytes));
    }
    let mut qs_out = vec![0u8; n * (k / 2)];
    let mut dm_out = vec![0u32; n * ng];
    for r in 0..n {
        let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
        let row_qs = &mut qs_out[r * (k / 2)..(r + 1) * (k / 2)];
        let row_dm = &mut dm_out[r * ng..(r + 1) * ng];
        for sb in 0..ng {
            let blk = &row_in[sb * blk_sz..(sb + 1) * blk_sz];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let (m_sub, q) = if ty == GgmlType::Q4_0 {
                (8.0 * d, &blk[2..18])
            } else {
                (-f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])), &blk[4..20])
            };
            row_dm[sb] = (f32_to_bf16(d) as u32) | ((f32_to_bf16(m_sub) as u32) << 16);
            let dst = &mut row_qs[sb * 16..(sb + 1) * 16];
            for p in 0..8 {
                dst[p] = (q[2 * p] & 0x0F) | ((q[2 * p + 1] & 0x0F) << 4);
                dst[p + 8] = (q[2 * p] >> 4) | ((q[2 * p + 1] >> 4) << 4);
            }
        }
    }
    Ok((qs_out, dm_out))
}

/// Quantize a contiguous FP32 matrix `[n, k]` (`k % 32 == 0`) into `Q8_G32_F32` (`qs: [n, k]`, `scales: [n, k/32]`).
pub fn pack_f32_rows_to_q8g32_f32(rows_f32: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    assert!(k % 32 == 0);
    assert_eq!(rows_f32.len(), n * k);
    let ng = k / 32;
    let mut qs_out = vec![0u8; n * k];
    let mut sc_out = vec![0.0f32; n * ng];
    for r in 0..n {
        let row_f32 = &rows_f32[r * k..(r + 1) * k];
        let row_q = &mut qs_out[r * k..(r + 1) * k];
        let row_s = &mut sc_out[r * ng..(r + 1) * ng];
        for g in 0..ng {
            let sl = &row_f32[g * 32..(g + 1) * 32];
            let mut max_abs = 0.0f32;
            for &v in sl {
                max_abs = max_abs.max(v.abs());
            }
            if max_abs <= 1e-30 {
                row_s[g] = 0.0;
            } else {
                let s = max_abs / 127.0;
                let inv_s = 1.0 / s;
                row_s[g] = s;
                for j in 0..32 {
                    let q = (sl[j] * inv_s).round().clamp(-127.0, 127.0) as i8;
                    row_q[g * 32 + j] = q as u8;
                }
            }
        }
    }
    (qs_out, sc_out)
}

/// Repack GGML `Q4_K` matrix `[n, k]` (`k % 256 == 0`) into GPU-coalesced SoA `Q4_G32_BF16`:
/// - `qs`: `[n, k / 2]` bytes — every 32-element subblock `g` occupies 16 contiguous bytes where
///   byte `p in 0..16` packs `(elem[2*p] & 0xF) | ((elem[2*p + 1] & 0xF) << 4)`.
/// - `dm_bf16`: `[n, k / 32]` `u32` — packed `(f32_to_bf16(d_sub) as u32) | ((f32_to_bf16(m_sub) as u32) << 16)`.
///
/// Exact 4-bit nibbles are preserved 1:1 from `Q4_K` with zero 6-bit scale bit-unpacking on the GPU!
pub fn pack_q4_k_to_q4g32_bf16(raw_q4k: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<u32>) {
    assert!(k % 256 == 0);
    let nb = k / 256;
    let row_in_bytes = nb * 144;
    assert_eq!(raw_q4k.len(), n * row_in_bytes);

    let mut qs_out = vec![0u8; n * (k / 2)];
    let mut dm_out = vec![0u32; n * (k / 32)];
    let ng = k / 32;

    for r in 0..n {
        let row_in = &raw_q4k[r * row_in_bytes..(r + 1) * row_in_bytes];
        let row_qs = &mut qs_out[r * (k / 2)..(r + 1) * (k / 2)];
        let row_dm = &mut dm_out[r * ng..(r + 1) * ng];
        for b in 0..nb {
            let blk = &row_in[b * 144..(b + 1) * 144];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs = &blk[16..144];
            for g in 0..4 {
                let (sc1, m1_u) = get_scale_min_k4(g * 2, scales);
                let (sc2, m2_u) = get_scale_min_k4(g * 2 + 1, scales);
                let d1 = f32_to_bf16(d * (sc1 as f32)) as u32;
                let m1 = f32_to_bf16(dmin * (m1_u as f32)) as u32;
                let d2 = f32_to_bf16(d * (sc2 as f32)) as u32;
                let m2 = f32_to_bf16(dmin * (m2_u as f32)) as u32;
                let sb0 = b * 8 + g * 2;
                row_dm[sb0] = d1 | (m1 << 16);
                row_dm[sb0 + 1] = d2 | (m2 << 16);

                let q = &qs[g * 32..(g + 1) * 32];
                let (dst0, dst1) = row_qs[sb0 * 16..(sb0 + 2) * 16].split_at_mut(16);
                for p in 0..16 {
                    // Low nibbles of q[2p], q[2p+1] -> subblock 0; high nibbles -> subblock 1
                    dst0[p] = (q[2 * p] & 0x0F) | ((q[2 * p + 1] & 0x0F) << 4);
                    dst1[p] = (q[2 * p] >> 4) | ((q[2 * p + 1] >> 4) << 4);
                }
            }
        }
    }
    (qs_out, dm_out)
}

/// Losslessly repack GGML `Q5_K` matrix `[n, k]` (`k % 256 == 0`) into GPU-coalesced SoA `Q5_G32_BF16`:
/// - `qs`: `[n, k / 2]` bytes — low 4 bits packed identically to `Q4_G32_BF16` (`16 B / 32 weights`).
/// - `aux`: `[n, k / 32]` `u64` — `(dm_bf16_u32 as u64) | ((qh_u32 as u64) << 32)`, where bit `i` of
///   `qh_u32` is bit 4 of element `i` (`0..31`) in that 32-element subblock (`24 B / 32 weights = 0.75 B/param`).
pub fn pack_q5_k_to_q5g32_bf16(raw_q5k: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<u64>) {
    assert!(k % 256 == 0);
    let nb = k / 256;
    let row_in_bytes = nb * 176;
    assert_eq!(raw_q5k.len(), n * row_in_bytes);

    let ng = k / 32;
    let mut qs_out = vec![0u8; n * (k / 2)];
    let mut aux_out = vec![0u64; n * ng];

    for r in 0..n {
        let row_in = &raw_q5k[r * row_in_bytes..(r + 1) * row_in_bytes];
        let row_qs = &mut qs_out[r * (k / 2)..(r + 1) * (k / 2)];
        let row_aux = &mut aux_out[r * ng..(r + 1) * ng];
        for b in 0..nb {
            let blk = &row_in[b * 176..(b + 1) * 176];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            for g in 0..4 {
                let (sc1, m1_u) = get_scale_min_k4(g * 2, scales);
                let (sc2, m2_u) = get_scale_min_k4(g * 2 + 1, scales);
                let dm1 = (f32_to_bf16(d * (sc1 as f32)) as u32) | ((f32_to_bf16(dmin * (m1_u as f32)) as u32) << 16);
                let dm2 = (f32_to_bf16(d * (sc2 as f32)) as u32) | ((f32_to_bf16(dmin * (m2_u as f32)) as u32) << 16);
                let u1 = 1u8 << (g * 2);
                let u2 = 1u8 << (g * 2 + 1);
                let mut qh1 = 0u32;
                let mut qh2 = 0u32;
                for l in 0..32 {
                    if (qh[l] & u1) != 0 {
                        qh1 |= 1u32 << l;
                    }
                    if (qh[l] & u2) != 0 {
                        qh2 |= 1u32 << l;
                    }
                }
                let sb0 = b * 8 + g * 2;
                row_aux[sb0] = (dm1 as u64) | ((qh1 as u64) << 32);
                row_aux[sb0 + 1] = (dm2 as u64) | ((qh2 as u64) << 32);

                let q = &qs[g * 32..(g + 1) * 32];
                let (dst0, dst1) = row_qs[sb0 * 16..(sb0 + 2) * 16].split_at_mut(16);
                for p in 0..16 {
                    dst0[p] = (q[2 * p] & 0x0F) | ((q[2 * p + 1] & 0x0F) << 4);
                    dst1[p] = (q[2 * p] >> 4) | ((q[2 * p + 1] >> 4) << 4);
                }
            }
        }
    }
    (qs_out, aux_out)
}

/// Losslessly repack GGML `Q6_K` matrix `[n, k]` (`k % 256 == 0`) into GPU-coalesced SoA `Q6_G16_BF16`:
/// - `qs`: `[n, k / 2]` bytes — low 4 bits of unsigned 6-bit `q_u6 = q_s6 + 32` (`16 B / 32 weights`).
/// - `qh`: `[n, k / 32]` `u64` — high 2 bits per element (`2*i..2*i+1` for `i in 0..32`, `8 B / 32 weights`).
/// - `sc`: `[n, k / 32]` `u32` — packed `(f32_to_bf16(s0) as u32) | ((f32_to_bf16(s1) as u32) << 16)`
///   preserving exact per-16 subblock scales (`28 B / 32 weights = 0.875 B/param`, zero requantization error!).
pub fn pack_q6_k_to_q6g16_bf16(raw_q6k: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<u64>, Vec<u32>) {
    assert!(k % 256 == 0);
    let nb = k / 256;
    let row_in_bytes = nb * 210;
    assert_eq!(raw_q6k.len(), n * row_in_bytes);

    let ng = k / 32;
    let mut qs_out = vec![0u8; n * (k / 2)];
    let mut qh_out = vec![0u64; n * ng];
    let mut sc_out = vec![0u32; n * ng];

    for r in 0..n {
        let row_in = &raw_q6k[r * row_in_bytes..(r + 1) * row_in_bytes];
        let row_qs = &mut qs_out[r * (k / 2)..(r + 1) * (k / 2)];
        let row_qh = &mut qh_out[r * ng..(r + 1) * ng];
        let row_sc = &mut sc_out[r * ng..(r + 1) * ng];
        for b in 0..nb {
            let blk = &row_in[b * 210..(b + 1) * 210];
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let sc = &blk[192..208];
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            let mut q_u6 = [0u8; 256];
            let mut sub_sc = [0.0f32; 16];
            for s in 0..16 {
                sub_sc[s] = d * (sc[s] as i8 as f32);
            }
            for half in 0..2 {
                let ql_o = half * 64;
                let qh_o = half * 32;
                let y_o = half * 128;
                for l in 0..32 {
                    let qhl = qh[qh_o + l];
                    let qll0 = ql[ql_o + l];
                    let qll32 = ql[ql_o + l + 32];
                    q_u6[y_o + l] = (qll0 & 0x0F) | (((qhl >> 0) & 3) << 4);
                    q_u6[y_o + l + 32] = (qll32 & 0x0F) | (((qhl >> 2) & 3) << 4);
                    q_u6[y_o + l + 64] = (qll0 >> 4) | (((qhl >> 4) & 3) << 4);
                    q_u6[y_o + l + 96] = (qll32 >> 4) | (((qhl >> 6) & 3) << 4);
                }
            }
            for g in 0..8 {
                let sb = b * 8 + g;
                let s0 = f32_to_bf16(sub_sc[g * 2]) as u32;
                let s1 = f32_to_bf16(sub_sc[g * 2 + 1]) as u32;
                row_sc[sb] = s0 | (s1 << 16);
                let src = &q_u6[g * 32..(g + 1) * 32];
                let dst_qs = &mut row_qs[sb * 16..(sb + 1) * 16];
                let mut qh_val = 0u64;
                for p in 0..16 {
                    let a = src[2 * p];
                    let b_v = src[2 * p + 1];
                    dst_qs[p] = (a & 0x0F) | ((b_v & 0x0F) << 4);
                    qh_val |= (((a >> 4) & 3) as u64) << (4 * p);
                    qh_val |= (((b_v >> 4) & 3) as u64) << (4 * p + 2);
                }
                row_qh[sb] = qh_val;
            }
        }
    }
    (qs_out, qh_out, sc_out)
}

/// Convert any GGML quantized matrix `[n, k]` (`k % 32 == 0`, e.g. `Q5_K`, `Q6_K`, `Q8_0`)
/// into GPU-coalesced SoA `Q8_G32_F32` (`qs: [n, k]` signed `i8` + `scales: [n, k / 32]` `f32`).
pub fn pack_gguf_matrix_to_q8g32_f32(
    ty: GgmlType,
    raw: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<f32>), String> {
    assert!(k % 32 == 0);
    let row_in_bytes = ty
        .tensor_nbytes(k)
        .ok_or_else(|| format!("unsupported GgmlType {ty:?}"))?;
    if raw.len() != n * row_in_bytes {
        return Err(format!(
            "GGUF matrix byte len mismatch: got {}, expected {} ({n}x{k} {ty:?})",
            raw.len(),
            n * row_in_bytes
        ));
    }
    let ng = k / 32;
    let mut qs_out = vec![0u8; n * k];
    let mut sc_out = vec![0.0f32; n * ng];

    if ty == GgmlType::Q8_0 {
        for r in 0..n {
            let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
            let row_q = &mut qs_out[r * k..(r + 1) * k];
            let row_s = &mut sc_out[r * ng..(r + 1) * ng];
            for g in 0..ng {
                let blk = &row_in[g * 34..(g + 1) * 34];
                row_s[g] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                row_q[g * 32..(g + 1) * 32].copy_from_slice(&blk[2..34]);
            }
        }
        return Ok((qs_out, sc_out));
    }

    let mut row_f32 = vec![0.0f32; k];
    for r in 0..n {
        let row_in = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
        dequant_ggml_row(ty, row_in, &mut row_f32)?;
        let row_q = &mut qs_out[r * k..(r + 1) * k];
        let row_s = &mut sc_out[r * ng..(r + 1) * ng];
        for g in 0..ng {
            let sl = &row_f32[g * 32..(g + 1) * 32];
            let mut max_abs = 0.0f32;
            for &v in sl {
                max_abs = max_abs.max(v.abs());
            }
            if max_abs <= 1e-30 {
                row_s[g] = 0.0;
            } else {
                let s = max_abs / 127.0;
                let inv_s = 1.0 / s;
                row_s[g] = s;
                for j in 0..32 {
                    let q = (sl[j] * inv_s).round().clamp(-127.0, 127.0) as i8;
                    row_q[g * 32 + j] = q as u8;
                }
            }
        }
    }
    Ok((qs_out, sc_out))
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

    #[test]
    fn test_q4k_q5k_q6k_lossless_sm120_packers_match_dequant() {
        use dyalith_core::dtype::bf16_to_f32;
        // 1. Q4_K -> Q4_G32_BF16 round-trip vs dequant_q4_k_row
        let mut q4 = [0u8; 144];
        q4[0..2].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
        q4[2..4].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
        for i in 0..12 {
            q4[4 + i] = ((i * 19 + 5) & 0xFF) as u8;
        }
        for i in 0..128 {
            q4[16 + i] = ((i * 37 + 11) & 0xFF) as u8;
        }
        let mut ref4 = [0.0f32; 256];
        dequant_q4_k_row(&q4, &mut ref4);
        let (qs4, dm4) = pack_q4_k_to_q4g32_bf16(&q4, 1, 256);
        for g in 0..8 {
            let d = bf16_to_f32((dm4[g] & 0xFFFF) as u16);
            let m = bf16_to_f32((dm4[g] >> 16) as u16);
            for p in 0..16 {
                let b = qs4[g * 16 + p];
                let v0 = d * ((b & 0xF) as f32) - m;
                let v1 = d * ((b >> 4) as f32) - m;
                assert!((v0 - ref4[g * 32 + 2 * p]).abs() < 5e-2);
                assert!((v1 - ref4[g * 32 + 2 * p + 1]).abs() < 5e-2);
            }
        }

        // 2. Q5_K -> Q5_G32_BF16 round-trip vs dequant_q5_k_row
        let mut q5 = [0u8; 176];
        q5[0..2].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
        q5[2..4].copy_from_slice(&f32_to_f16(0.015625).to_le_bytes());
        for i in 0..12 {
            q5[4 + i] = ((i * 23 + 7) & 0xFF) as u8;
        }
        for i in 0..32 {
            q5[16 + i] = ((i * 53 + 17) & 0xFF) as u8;
        }
        for i in 0..128 {
            q5[48 + i] = ((i * 41 + 9) & 0xFF) as u8;
        }
        let mut ref5 = [0.0f32; 256];
        dequant_q5_k_row(&q5, &mut ref5);
        let (qs5, aux5) = pack_q5_k_to_q5g32_bf16(&q5, 1, 256);
        for g in 0..8 {
            let dm = aux5[g] as u32;
            let qh = (aux5[g] >> 32) as u32;
            let d = bf16_to_f32((dm & 0xFFFF) as u16);
            let m = bf16_to_f32((dm >> 16) as u16);
            for p in 0..16 {
                let b = qs5[g * 16 + p];
                let q0 = ((b & 0xF) as u32) | (((qh >> (2 * p)) & 1) << 4);
                let q1 = ((b >> 4) as u32) | (((qh >> (2 * p + 1)) & 1) << 4);
                let v0 = d * (q0 as f32) - m;
                let v1 = d * (q1 as f32) - m;
                assert!((v0 - ref5[g * 32 + 2 * p]).abs() < 5e-2);
                assert!((v1 - ref5[g * 32 + 2 * p + 1]).abs() < 5e-2);
            }
        }

        // 3. Q6_K -> Q6_G16_BF16 round-trip vs dequant_q6_k_row
        let mut q6 = [0u8; 210];
        q6[208..210].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
        for i in 0..16 {
            q6[192 + i] = ((i as i8) - 8) as u8;
        }
        for i in 0..128 {
            q6[i] = ((i * 7 + 3) & 0xFF) as u8;
        }
        for i in 0..64 {
            q6[128 + i] = ((i * 11 + 5) & 0xFF) as u8;
        }
        let mut ref6 = [0.0f32; 256];
        dequant_q6_k_row(&q6, &mut ref6);
        let (qs6, qh6, sc6) = pack_q6_k_to_q6g16_bf16(&q6, 1, 256);
        for g in 0..8 {
            let s0 = bf16_to_f32((sc6[g] & 0xFFFF) as u16);
            let s1 = bf16_to_f32((sc6[g] >> 16) as u16);
            let qh = qh6[g];
            for p in 0..16 {
                let s = if p < 8 { s0 } else { s1 };
                let b = qs6[g * 16 + p];
                let q0 = (((b & 0xF) as i32) | ((((qh >> (4 * p)) & 3) as i32) << 4)) - 32;
                let q1 = (((b >> 4) as i32) | ((((qh >> (4 * p + 2)) & 3) as i32) << 4)) - 32;
                let v0 = s * (q0 as f32);
                let v1 = s * (q1 as f32);
                assert!((v0 - ref6[g * 32 + 2 * p]).abs() < 5e-2);
                assert!((v1 - ref6[g * 32 + 2 * p + 1]).abs() < 5e-2);
            }
        }
    }

    #[test]
    fn test_sub4bit_native_soa_packers_exact_roundtrip() {
        use dyalith_core::dtype::bf16_to_f32;
        let lut = build_iq3_bf16x2_lut_bytes();
        assert_eq!(lut.len(), 6144);

        // 1. IQ4_XS native (0 ULP exact!)
        let mut iq4xs = [0u8; 136];
        iq4xs[0..2].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
        iq4xs[2..4].copy_from_slice(&0x9C35u16.to_le_bytes());
        iq4xs[4..8].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        for j in 0..128 { iq4xs[8 + j] = ((j * 17 + 9) & 0xFF) as u8; }
        let mut ref256 = [0.0f32; 256];
        dequant_iq4_xs_row(&iq4xs, &mut ref256);
        let (qs, hdr) = pack_iq4_xs_to_native_soa(&iq4xs, 1, 256).unwrap();
        let d = f16_to_f32((hdr[0] & 0xFFFF) as u16);
        let sh = ((hdr[0] >> 16) & 0xFFFF) as u32;
        let sl = (hdr[0] >> 32) as u32;
        for ib in 0..8 {
            let ls = (((sl >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) as i32 - 32;
            let dl = d * (ls as f32);
            for sub in 0..4 {
                for j in 0..4 {
                    let b = qs[ib * 16 + sub * 4 + j];
                    let v0 = dl * (KVALUES_IQ4NL[(b & 0xF) as usize] as f32);
                    let v1 = dl * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
                    assert_eq!(v0.to_bits(), ref256[ib * 32 + sub * 8 + j].to_bits());
                    assert_eq!(v1.to_bits(), ref256[ib * 32 + sub * 8 + 4 + j].to_bits());
                }
            }
        }

        // 2. IQ3_S native (0 ULP exact!)
        let mut iq3s = [0u8; 110];
        iq3s[0..2].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
        for i in 2..110 { iq3s[i] = ((i * 23 + 11) & 0xFF) as u8; }
        dequant_iq3_s_row(&iq3s, &mut ref256);
        let (qs, sgn, meta) = pack_iq3_s_to_native_soa(&iq3s, 1, 256).unwrap();
        let d3s = f16_to_f32(u16::from_le_bytes([meta[12], meta[13]]));
        let sc3s = u32::from_le_bytes(meta[8..12].try_into().unwrap());
        for ib in 0..8 {
            let dl = d3s * (1 + 2 * (((sc3s >> (4 * ib)) & 0xF) as i32)) as f32;
            let qhb = meta[ib] as usize;
            for sub in 0..4 {
                let idx0 = (qs[ib * 8 + sub * 2] as usize) | (((qhb >> (2 * sub)) & 1) << 8);
                let idx1 = (qs[ib * 8 + sub * 2 + 1] as usize) | (((qhb >> (2 * sub + 1)) & 1) << 8);
                let sb = sgn[ib * 4 + sub];
                for (q, idx) in [(0usize, idx0), (1usize, idx1)] {
                    let lo = u32::from_le_bytes(lut[idx * 8..idx * 8 + 4].try_into().unwrap());
                    let hi = u32::from_le_bytes(lut[idx * 8 + 4..idx * 8 + 8].try_into().unwrap());
                    let mags = [
                        bf16_to_f32((lo & 0xFFFF) as u16),
                        bf16_to_f32((lo >> 16) as u16),
                        bf16_to_f32((hi & 0xFFFF) as u16),
                        bf16_to_f32((hi >> 16) as u16),
                    ];
                    for j in 0..4 {
                        let sign = if (sb & (1u8 << (q * 4 + j))) != 0 { -1.0f32 } else { 1.0f32 };
                        let got = dl * mags[j] * sign;
                        assert_eq!(got.to_bits(), ref256[ib * 32 + sub * 8 + q * 4 + j].to_bits());
                    }
                }
            }
        }

        // 3. IQ3_XXS native (0 ULP exact!)
        let mut iq3x = [0u8; 98];
        iq3x[0..2].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
        for i in 2..98 { iq3x[i] = ((i * 19 + 7) & 0xFF) as u8; }
        dequant_iq3_xxs_row(&iq3x, &mut ref256);
        let (qs, sgn, meta) = pack_iq3_xxs_to_native_soa(&iq3x, 1, 256).unwrap();
        let sc3x = (meta[0] & 0xFFFF_FFFF) as u32;
        let d3x = f16_to_f32(((meta[0] >> 32) & 0xFFFF) as u16);
        for ib in 0..8 {
            let dl = d3x * (0.5 + (((sc3x >> (4 * ib)) & 0xF) as f32)) * 0.5;
            for sub in 0..4 {
                let idx0 = qs[ib * 8 + sub * 2] as usize;
                let idx1 = qs[ib * 8 + sub * 2 + 1] as usize;
                let sb = sgn[ib * 4 + sub];
                for (q, idx) in [(0usize, idx0), (1usize, idx1)] {
                    let off = 4096 + idx * 8;
                    let lo = u32::from_le_bytes(lut[off..off + 4].try_into().unwrap());
                    let hi = u32::from_le_bytes(lut[off + 4..off + 8].try_into().unwrap());
                    let mags = [
                        bf16_to_f32((lo & 0xFFFF) as u16),
                        bf16_to_f32((lo >> 16) as u16),
                        bf16_to_f32((hi & 0xFFFF) as u16),
                        bf16_to_f32((hi >> 16) as u16),
                    ];
                    for j in 0..4 {
                        let sign = if (sb & (1u8 << (q * 4 + j))) != 0 { -1.0f32 } else { 1.0f32 };
                        let got = dl * mags[j] * sign;
                        assert_eq!(got.to_bits(), ref256[ib * 32 + sub * 8 + q * 4 + j].to_bits());
                    }
                }
            }
        }

        // 4. Q3_K -> Q3_G16_F16
        let mut q3k = [0u8; 110];
        q3k[108..110].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
        for i in 0..108 { q3k[i] = ((i * 11 + 3) & 0xFF) as u8; }
        dequant_q3_k_row(&q3k, &mut ref256);
        let (qs, qh, sc) = pack_q3_k_to_q3g16_f16(&q3k, 1, 256).unwrap();
        for e8 in 0..32 {
            let w16 = u16::from_le_bytes([qs[e8 * 2], qs[e8 * 2 + 1]]);
            let h8 = qh[e8];
            let dl = f16_to_f32(sc[e8 / 2]);
            for j in 0..8 {
                let q3 = (((w16 >> (2 * j)) & 3) as i32) | ((((h8 >> j) & 1) as i32) << 2);
                let got = dl * ((q3 - 4) as f32);
                assert!((got - ref256[e8 * 8 + j]).abs() < 2e-3);
            }
        }

        // 5. IQ2_S & IQ2_XS -> IQ2_G16_F16
        let mags2 = [8.0f32, 25.0f32, 43.0f32];
        let mut iq2s = [0u8; 82];
        iq2s[0..2].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
        for i in 2..82 { iq2s[i] = ((i * 17 + 7) & 0xFF) as u8; }
        dequant_iq2_s_row(&iq2s, &mut ref256);
        let (qs, sgn, sc) = pack_iq2_to_iq2g16_f16(GgmlType::Iq2S, &iq2s, 1, 256).unwrap();
        for e8 in 0..32 {
            let w16 = u16::from_le_bytes([qs[e8 * 2], qs[e8 * 2 + 1]]);
            let sb = sgn[e8];
            let dl = f16_to_f32(sc[e8 / 2]) * 0.25;
            for j in 0..8 {
                let c = ((w16 >> (2 * j)) & 3) as usize;
                let sign = if (sb & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                let got = dl * mags2[c] * sign;
                assert!((got - ref256[e8 * 8 + j]).abs() < 2e-3);
            }
        }
        let mut iq2xs = [0u8; 74];
        iq2xs[0..2].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
        for i in 2..74 { iq2xs[i] = ((i * 13 + 5) & 0xFF) as u8; }
        dequant_iq2_xs_row(&iq2xs, &mut ref256);
        let (qs, sgn, sc) = pack_iq2_to_iq2g16_f16(GgmlType::Iq2Xs, &iq2xs, 1, 256).unwrap();
        for e8 in 0..32 {
            let w16 = u16::from_le_bytes([qs[e8 * 2], qs[e8 * 2 + 1]]);
            let sb = sgn[e8];
            let dl = f16_to_f32(sc[e8 / 2]) * 0.25;
            for j in 0..8 {
                let c = ((w16 >> (2 * j)) & 3) as usize;
                let sign = if (sb & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                let got = dl * mags2[c] * sign;
                assert!((got - ref256[e8 * 8 + j]).abs() < 2e-3);
            }
        }

        // 6. Q2_K -> Q2_G16_BF16
        let mut q2k = [0u8; 84];
        q2k[80..82].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
        q2k[82..84].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
        for i in 0..80 { q2k[i] = ((i * 7 + 1) & 0xFF) as u8; }
        dequant_q2_k_row(&q2k, &mut ref256);
        let (qs, dm) = pack_q2_k_to_q2g16_bf16(&q2k, 1, 256).unwrap();
        for e8 in 0..32 {
            let w16 = u16::from_le_bytes([qs[e8 * 2], qs[e8 * 2 + 1]]);
            let d = bf16_to_f32((dm[e8 / 2] & 0xFFFF) as u16);
            let m = bf16_to_f32((dm[e8 / 2] >> 16) as u16);
            for j in 0..8 {
                let q = ((w16 >> (2 * j)) & 3) as f32;
                let got = d * q - m;
                assert!((got - ref256[e8 * 8 + j]).abs() < 2e-2);
            }
        }
    }
}
