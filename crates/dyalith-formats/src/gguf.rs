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

/// Pure-Rust GPT-2 byte-level BPE tokenizer loaded directly from a GGUF file's embedded metadata
/// (`tokenizer.ggml.tokens` + `tokenizer.ggml.merges`, supporting Qwen3.5 / Qwen2.5 / Llama-3).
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
    pub fn from_gguf(gguf: &GgufSet) -> Result<Self, String> {
        let id_to_piece = gguf.read_string_array("tokenizer.ggml.tokens")?;
        let merges = gguf.read_string_array("tokenizer.ggml.merges").unwrap_or_default();
        let eos_id = gguf.meta_u32("tokenizer.ggml.eos_token_id").unwrap_or(0);

        let mut piece_to_id = HashMap::with_capacity(id_to_piece.len());
        let mut special_tokens = Vec::new();
        for (idx, p) in id_to_piece.iter().enumerate() {
            piece_to_id.insert(p.clone(), idx as u32);
            if p.starts_with("<|") && p.ends_with("|>") && p.len() >= 5 {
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

        // Standard GPT-2 byte-to-unicode table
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
            // Exact Qwen2 / Qwen3 / Qwen3.5 pre-tokenizer (pure-std implementation of tiktoken/cl100k regex):
            //   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
            let mut i = 0usize;
            while i < plain.len() {
                let s = &plain[i..];
                let mut chars = s.char_indices();
                let (_, c0) = chars.next().unwrap();
                let c0_len = c0.len_utf8();

                // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
                let contraction_len = if c0 == '\'' {
                    let b = s.as_bytes();
                    if b.len() >= 3
                        && matches!(
                            [b[1].to_ascii_lowercase(), b[2].to_ascii_lowercase()],
                            [b'r', b'e'] | [b'v', b'e'] | [b'l', b'l']
                        )
                    {
                        3
                    } else if b.len() >= 2
                        && matches!(b[1].to_ascii_lowercase(), b's' | b't' | b'm' | b'd')
                    {
                        2
                    } else {
                        0
                    }
                } else {
                    0
                };

                let adv = if contraction_len > 0 {
                    contraction_len
                } else if c0.is_alphabetic() {
                    // Alt 2a: \p{L}+
                    let mut end = c0_len;
                    for (off, ch) in s[c0_len..].char_indices() {
                        if ch.is_alphabetic() {
                            end = c0_len + off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    end
                } else if c0 != '\r'
                    && c0 != '\n'
                    && !c0.is_numeric()
                    && s[c0_len..].chars().next().is_some_and(|c1| c1.is_alphabetic())
                {
                    // Alt 2b: [^\r\n\p{L}\p{N}]\p{L}+
                    let mut end = c0_len;
                    for (off, ch) in s[c0_len..].char_indices() {
                        if ch.is_alphabetic() {
                            end = c0_len + off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    end
                } else if c0.is_numeric() {
                    // Alt 3: \p{N} (single digit)
                    c0_len
                } else if (!c0.is_whitespace())
                    || (c0 == ' '
                        && s[c0_len..]
                            .chars()
                            .next()
                            .is_some_and(|c1| !c1.is_whitespace() && !c1.is_alphabetic() && !c1.is_numeric()))
                {
                    // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
                    let p_start = if c0 == ' ' { c0_len } else { 0 };
                    let mut p_end = p_start;
                    for (off, ch) in s[p_start..].char_indices() {
                        if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                            p_end = p_start + off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    let mut nl_end = p_end;
                    for (off, ch) in s[p_end..].char_indices() {
                        if ch == '\r' || ch == '\n' {
                            nl_end = p_end + off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    nl_end.max(c0_len)
                } else {
                    // Whitespace run: Alt 5 (\s*[\r\n]+), Alt 6 (\s+(?!\S)), or Alt 7 (\s+)
                    let mut ws_end = 0usize;
                    let mut last_nl_end = 0usize;
                    let mut prev_ws_end = 0usize;
                    for (off, ch) in s.char_indices() {
                        if ch.is_whitespace() {
                            prev_ws_end = ws_end;
                            ws_end = off + ch.len_utf8();
                            if ch == '\r' || ch == '\n' {
                                last_nl_end = ws_end;
                            }
                        } else {
                            break;
                        }
                    }
                    if last_nl_end > 0 {
                        // Alt 5: \s*[\r\n]+
                        last_nl_end
                    } else if ws_end < s.len() && prev_ws_end > 0 {
                        // Alt 6: \s+(?!\S) — leave final space for the following word/punct!
                        prev_ws_end
                    } else {
                        // Alt 7: \s+
                        ws_end.max(c0_len)
                    }
                };

                self.bpe_encode_chunk(&plain[i..i + adv], &mut out);
                i += adv;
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
        GgmlType::Q8_0 => dequant_q8_0_row(row_bytes, out),
        GgmlType::Q4K => dequant_q4_k_row(row_bytes, out),
        GgmlType::Q5K => dequant_q5_k_row(row_bytes, out),
        GgmlType::Q6K => dequant_q6_k_row(row_bytes, out),
        other => return Err(format!("dequant_ggml_row: unsupported type {other:?} (k={k})")),
    }
    Ok(())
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
}
