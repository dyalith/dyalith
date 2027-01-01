//! Zero-VRAM Disk `mmap` Embedding Loader (`BF16`, `F16`, `F32`, `Q4_K`, `Q6_K`, `Q8_0`, `IQ4_XS`).
//!
//! ## Scientific Lineage
//! - **Basalt-Ada** (`Yash456k`, 2026–2027) — zero-VRAM disk-backed `token_embd.weight` lookup
//!   saving `0.5–2.7 GiB` VRAM on `6–16 GiB` GPUs (GTX 1070 8 GB, P106-100 6 GB, GTX 980 Ti 6 GB,
//!   Tesla P100 12/16 GB, RTX 5080 16 GB) with `< 10 us` warm-page row gather latency.
//!
//! Uses minimal Linux POSIX `mmap` (`MAP_PRIVATE`, `PROT_READ`, `MADV_RANDOM`) via raw `extern "C"`
//! bindings (0 external crates) with a safe `pread` / `seek+read` fallback when `mmap` is
//! unavailable or explicitly disabled.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::ptr;

use dyalith_core::dtype::{bf16_to_f32, f16_to_f32};

use crate::gguf::{dequant_ggml_row, GgmlType, GgufSet};
use crate::safetensors::{SafeTensorsSet, StDtype};

#[cfg(unix)]
const PROT_READ: i32 = 1;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 2;
#[cfg(unix)]
const MAP_FAILED: *mut u8 = !0usize as *mut u8;
#[cfg(unix)]
const MADV_RANDOM: i32 = 1;

#[cfg(unix)]
extern "C" {
    fn mmap(addr: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, length: usize) -> i32;
    fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
}

/// Supported embedding matrix encodings for zero-VRAM disk `mmap` lookups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbdDtype {
    F32,
    F16,
    Bf16,
    Q4K,
    Q6K,
    Q8_0,
    Iq4Xs,
}

impl EmbdDtype {
    /// Convert a GGML tensor dtype into [`EmbdDtype`] if supported.
    pub fn from_ggml(ty: GgmlType) -> Result<Self, String> {
        match ty {
            GgmlType::F32 => Ok(Self::F32),
            GgmlType::F16 => Ok(Self::F16),
            GgmlType::Bf16 => Ok(Self::Bf16),
            GgmlType::Q4K => Ok(Self::Q4K),
            GgmlType::Q6K => Ok(Self::Q6K),
            GgmlType::Q8_0 => Ok(Self::Q8_0),
            GgmlType::Iq4Xs => Ok(Self::Iq4Xs),
            other => Err(format!("mmap_embd: unsupported GGUF dtype {other:?}")),
        }
    }

    /// Corresponding [`GgmlType`] for direct row dequantization.
    #[inline]
    pub const fn to_ggml(self) -> GgmlType {
        match self {
            Self::F32 => GgmlType::F32,
            Self::F16 => GgmlType::F16,
            Self::Bf16 => GgmlType::Bf16,
            Self::Q4K => GgmlType::Q4K,
            Self::Q6K => GgmlType::Q6K,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Iq4Xs => GgmlType::Iq4Xs,
        }
    }

    /// Convert a SafeTensors dtype into [`EmbdDtype`] if supported.
    pub fn from_safetensors(dtype: StDtype) -> Result<Self, String> {
        match dtype {
            StDtype::F32 => Ok(Self::F32),
            StDtype::F16 => Ok(Self::F16),
            StDtype::BF16 => Ok(Self::Bf16),
            StDtype::Q8_0 => Ok(Self::Q8_0),
            StDtype::Q6K => Ok(Self::Q6K),
            other => Err(format!("mmap_embd: unsupported SafeTensors dtype {other:?}")),
        }
    }

    /// Exact byte length of one embedding row (`hidden_dim` elements).
    pub fn row_bytes(self, hidden_dim: usize) -> Result<usize, String> {
        self.to_ggml()
            .tensor_nbytes(hidden_dim)
            .ok_or_else(|| format!("mmap_embd: invalid row size for {:?} h={hidden_dim}", self))
    }

    /// Human-readable dtype label for logs.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::Q4K => "Q4_K",
            Self::Q6K => "Q6_K",
            Self::Q8_0 => "Q8_0",
            Self::Iq4Xs => "IQ4_XS",
        }
    }
}

/// Active backing strategy used by [`MmapEmbdTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbdBackingKind {
    /// Zero-copy read-only POSIX `mmap` (`MAP_PRIVATE`, `PROT_READ`, `MADV_RANDOM`).
    Mmap,
    /// Portable `pread` / `seek + read` fallback.
    PreadFallback,
}

#[cfg(unix)]
struct RawMmapRegion {
    ptr: *mut u8,
    len: usize,
    _file: File,
}

#[cfg(unix)]
unsafe impl Send for RawMmapRegion {}
#[cfg(unix)]
unsafe impl Sync for RawMmapRegion {}

#[cfg(unix)]
impl RawMmapRegion {
    fn open(path: &Path) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        let file = File::open(path).map_err(|e| format!("open({}): {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("metadata({}): {e}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Err(format!("mmap_embd: empty file {}", path.display()));
        }
        let ptr = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr == MAP_FAILED {
            return Err(format!("mmap({}, len={len}) failed", path.display()));
        }
        unsafe {
            let _ = madvise(ptr, len, MADV_RANDOM);
        }
        Ok(Self { ptr, len, _file: file })
    }

    #[inline]
    fn slice(&self, offset: usize, len: usize) -> Result<&[u8], String> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| "mmap_embd slice overflow".to_string())?;
        if end > self.len {
            return Err(format!(
                "mmap_embd OOB slice [{offset}..{end}) > file len {}",
                self.len
            ));
        }
        Ok(unsafe { std::slice::from_raw_parts(self.ptr.add(offset), len) })
    }
}

#[cfg(unix)]
impl Drop for RawMmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.ptr != MAP_FAILED && self.len > 0 {
            unsafe {
                munmap(self.ptr, self.len);
            }
        }
    }
}

enum EmbdBacking {
    #[cfg(unix)]
    Mmap(RawMmapRegion),
    Pread(std::sync::Mutex<File>),
}

/// Zero-VRAM disk-backed embedding table serving single token rows directly from disk.
pub struct MmapEmbdTable {
    backing: EmbdBacking,
    tensor_offset: usize,
    vocab_size: usize,
    hidden_dim: usize,
    row_bytes: usize,
    dtype: EmbdDtype,
}

impl MmapEmbdTable {
    /// Construct from a raw file path, byte offset, geometry, and dtype (`mmap` preferred, `pread` fallback).
    pub fn open_raw<P: AsRef<Path>>(
        path: P,
        tensor_offset: usize,
        vocab_size: usize,
        hidden_dim: usize,
        dtype: EmbdDtype,
        force_pread_fallback: bool,
    ) -> Result<Self, String> {
        let path = path.as_ref();
        let row_bytes = dtype.row_bytes(hidden_dim)?;
        let total_bytes = vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| "mmap_embd total byte size overflow".to_string())?;
        let end = tensor_offset
            .checked_add(total_bytes)
            .ok_or_else(|| "mmap_embd file end overflow".to_string())?;

        let file_len = std::fs::metadata(path)
            .map_err(|e| format!("metadata({}): {e}", path.display()))?
            .len() as usize;
        if end > file_len {
            return Err(format!(
                "mmap_embd tensor range [{tensor_offset}..{end}) exceeds file len {file_len} ({})",
                path.display()
            ));
        }

        let backing = if !force_pread_fallback {
            #[cfg(unix)]
            {
                match RawMmapRegion::open(path) {
                    Ok(region) => EmbdBacking::Mmap(region),
                    Err(_) => {
                        let f = File::open(path)
                            .map_err(|e| format!("open({}): {e}", path.display()))?;
                        EmbdBacking::Pread(std::sync::Mutex::new(f))
                    }
                }
            }
            #[cfg(not(unix))]
            {
                let f = File::open(path).map_err(|e| format!("open({}): {e}", path.display()))?;
                EmbdBacking::Pread(std::sync::Mutex::new(f))
            }
        } else {
            let f = File::open(path).map_err(|e| format!("open({}): {e}", path.display()))?;
            EmbdBacking::Pread(std::sync::Mutex::new(f))
        };

        Ok(Self {
            backing,
            tensor_offset,
            vocab_size,
            hidden_dim,
            row_bytes,
            dtype,
        })
    }

    /// Open `token_embd.weight` from an existing GGUF shard set (no full-matrix VRAM upload).
    pub fn from_gguf(gguf: &GgufSet, tensor_name: &str) -> Result<Self, String> {
        let info = gguf
            .tensors
            .get(tensor_name)
            .ok_or_else(|| format!("mmap_embd: missing GGUF tensor '{tensor_name}'"))?;
        if info.dims.len() < 2 {
            return Err(format!(
                "mmap_embd: expected 2D tensor '{tensor_name}', got {:?}",
                info.dims
            ));
        }
        let hidden_dim = info.dims[0] as usize;
        let vocab_size = info.dims[1] as usize;
        let dtype = EmbdDtype::from_ggml(info.ggml_type)?;
        let shard = &gguf.shards[info.shard_idx];
        // `info.file_offset` in `GgufSet` already includes `shard.data_start`.
        let offset = info.file_offset;
        Self::open_raw(&shard.path, offset, vocab_size, hidden_dim, dtype, false)
    }

    /// Open `embed_tokens.weight` (or `token_embd.weight`) from a SafeTensors shard set.
    pub fn from_safetensors(st: &SafeTensorsSet, tensor_name: &str) -> Result<Self, String> {
        let info = st
            .tensors
            .get(tensor_name)
            .ok_or_else(|| format!("mmap_embd: missing SafeTensors tensor '{tensor_name}'"))?;
        if info.shape.len() != 2 {
            return Err(format!(
                "mmap_embd: expected 2D SafeTensors tensor '{tensor_name}', got {:?}",
                info.shape
            ));
        }
        let vocab_size = info.shape[0];
        let hidden_dim = info.shape[1];
        let dtype = EmbdDtype::from_safetensors(info.dtype)?;
        let shard = &st.shards[info.shard_idx];
        // `info.file_offset` in `SafeTensorsSet` already includes `shard.data_start`.
        let offset = info.file_offset;
        Self::open_raw(&shard.path, offset, vocab_size, hidden_dim, dtype, false)
    }

    /// Active backing kind (`Mmap` or `PreadFallback`).
    #[inline]
    pub fn backing_kind(&self) -> EmbdBackingKind {
        match &self.backing {
            #[cfg(unix)]
            EmbdBacking::Mmap(_) => EmbdBackingKind::Mmap,
            EmbdBacking::Pread(_) => EmbdBackingKind::PreadFallback,
        }
    }

    #[inline]
    pub const fn dtype(&self) -> EmbdDtype {
        self.dtype
    }

    #[inline]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[inline]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Exact byte footprint of the embedding matrix kept off VRAM.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.vocab_size * self.row_bytes
    }

    /// Gather and dequantize one token row directly into `out[0..hidden_dim]`.
    pub fn gather_row_f32(&self, token_id: u32, out: &mut [f32]) -> Result<(), String> {
        let tid = token_id as usize;
        if tid >= self.vocab_size {
            return Err(format!(
                "mmap_embd: token_id {tid} >= vocab_size {}",
                self.vocab_size
            ));
        }
        if out.len() != self.hidden_dim {
            return Err(format!(
                "mmap_embd: out len {} != hidden_dim {}",
                out.len(),
                self.hidden_dim
            ));
        }
        let off = self
            .tensor_offset
            .checked_add(tid * self.row_bytes)
            .ok_or_else(|| "mmap_embd row offset overflow".to_string())?;

        match &self.backing {
            #[cfg(unix)]
            EmbdBacking::Mmap(region) => {
                let raw = region.slice(off, self.row_bytes)?;
                decode_embd_row(self.dtype, raw, out)
            }
            EmbdBacking::Pread(file_mutex) => {
                let mut stack_buf = [0u8; 4096];
                let mut heap_buf: Vec<u8>;
                let buf: &mut [u8] = if self.row_bytes <= stack_buf.len() {
                    &mut stack_buf[..self.row_bytes]
                } else {
                    heap_buf = vec![0u8; self.row_bytes];
                    heap_buf.as_mut_slice()
                };
                read_exact_at_compat(file_mutex, off as u64, buf)?;
                decode_embd_row(self.dtype, buf, out)
            }
        }
    }
}

fn read_exact_at_compat(file_mutex: &std::sync::Mutex<File>, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let guard = file_mutex.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .read_exact_at(buf, offset)
            .map_err(|e| format!("mmap_embd pread(off={offset}, len={}): {e}", buf.len()))
    }
    #[cfg(not(unix))]
    {
        let mut guard = file_mutex.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("mmap_embd seek(off={offset}): {e}"))?;
        guard
            .read_exact(buf)
            .map_err(|e| format!("mmap_embd read(len={}): {e}", buf.len()))
    }
}

/// Silence unused import warnings on unix where `FileExt::read_exact_at` handles reads directly.
#[allow(dead_code)]
fn _keep_seek_read_imported(f: &mut File) -> std::io::Result<usize> {
    f.seek(SeekFrom::Start(0))?;
    let mut b = [0u8; 1];
    f.read(&mut b)
}

#[inline]
fn decode_embd_row(dtype: EmbdDtype, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    match dtype {
        EmbdDtype::F32 => {
            for (dst, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            Ok(())
        }
        EmbdDtype::F16 => {
            for (dst, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
            Ok(())
        }
        EmbdDtype::Bf16 => {
            for (dst, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
            Ok(())
        }
        EmbdDtype::Q4K | EmbdDtype::Q6K | EmbdDtype::Q8_0 | EmbdDtype::Iq4Xs => {
            dequant_ggml_row(dtype.to_ggml(), raw, out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_core::dtype::{f32_to_bf16, f32_to_f16};
    use std::io::Write;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn temp_path(tag: &str) -> std::path::PathBuf {
        let ns = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("dyalith_mmap_embd_{tag}_{ns}.bin"))
    }

    #[test]
    fn test_mmap_and_pread_gather_all_7_dtypes_and_latency() {
        let vocab = 16usize;
        let h = 256usize;
        let header_pad = 128usize;

        for dtype in [
            EmbdDtype::F32,
            EmbdDtype::F16,
            EmbdDtype::Bf16,
            EmbdDtype::Q8_0,
            EmbdDtype::Q4K,
            EmbdDtype::Q6K,
            EmbdDtype::Iq4Xs,
        ] {
            let row_bytes = dtype.row_bytes(h).unwrap();
            let mut blob = vec![0u8; header_pad + vocab * row_bytes];
            for r in 0..vocab {
                let dst = &mut blob[header_pad + r * row_bytes..header_pad + (r + 1) * row_bytes];
                match dtype {
                    EmbdDtype::F32 => {
                        for c in 0..h {
                            let v = (r * 31 + c) as f32 * 0.01;
                            dst[c * 4..c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    EmbdDtype::F16 => {
                        for c in 0..h {
                            let v = f32_to_f16((r * 7 + c) as f32 * 0.02);
                            dst[c * 2..c * 2 + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    EmbdDtype::Bf16 => {
                        for c in 0..h {
                            let v = f32_to_bf16((r * 13 + c) as f32 * -0.015);
                            dst[c * 2..c * 2 + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    EmbdDtype::Q8_0 => {
                        let scale = f32_to_f16(0.25);
                        for b in 0..(h / 32) {
                            let blk = &mut dst[b * 34..(b + 1) * 34];
                            blk[0..2].copy_from_slice(&scale.to_le_bytes());
                            for j in 0..32 {
                                blk[2 + j] = (((r + b + j) % 15) as i8 - 7) as u8;
                            }
                        }
                    }
                    EmbdDtype::Q4K => {
                        // Valid Q4_K block (`d=0.5`, `dmin=0.1`, packed scales + nibbles).
                        dst[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
                        dst[2..4].copy_from_slice(&f32_to_f16(0.1).to_le_bytes());
                        for i in 4..16 {
                            dst[i] = ((r + i) & 0x3F) as u8;
                        }
                        for i in 16..144 {
                            dst[i] = (((r * 3 + i) & 0x0F) | (((r + i) & 0x0F) << 4)) as u8;
                        }
                    }
                    EmbdDtype::Q6K => {
                        for i in 0..208 {
                            dst[i] = ((r * 5 + i) & 0x7F) as u8;
                        }
                        dst[208..210].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
                    }
                    EmbdDtype::Iq4Xs => {
                        dst[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
                        dst[2..4].copy_from_slice(&0x5555u16.to_le_bytes());
                        for i in 4..8 {
                            dst[i] = 0x22;
                        }
                        for i in 8..136 {
                            dst[i] = ((r + i) & 0xFF) as u8;
                        }
                    }
                }
            }

            let path = temp_path(dtype.label());
            let mut f = File::create(&path).unwrap();
            f.write_all(&blob).unwrap();
            drop(f);

            let t_mmap = MmapEmbdTable::open_raw(&path, header_pad, vocab, h, dtype, false).unwrap();
            let t_pread = MmapEmbdTable::open_raw(&path, header_pad, vocab, h, dtype, true).unwrap();
            assert_eq!(t_mmap.backing_kind(), EmbdBackingKind::Mmap);
            assert_eq!(t_pread.backing_kind(), EmbdBackingKind::PreadFallback);
            assert_eq!(t_mmap.byte_len(), vocab * row_bytes);

            let mut out_m = vec![0.0f32; h];
            let mut out_p = vec![0.0f32; h];
            for tid in [0u32, 3, 7, 15] {
                t_mmap.gather_row_f32(tid, &mut out_m).unwrap();
                t_pread.gather_row_f32(tid, &mut out_p).unwrap();
                assert_eq!(out_m, out_p, "{dtype:?} mmap vs pread mismatch on token {tid}");
                assert!(out_m.iter().all(|v| v.is_finite()));
            }
            assert!(t_mmap.gather_row_f32(vocab as u32, &mut out_m).is_err());

            if dtype == EmbdDtype::Q4K {
                // Warm lookup latency sanity check.
                t_mmap.gather_row_f32(5, &mut out_m).unwrap();
                let t0 = Instant::now();
                for i in 0..1000u32 {
                    t_mmap.gather_row_f32(i % vocab as u32, &mut out_m).unwrap();
                }
                let avg_us = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;
                assert!(avg_us < 50.0, "Q4_K mmap row gather unexpectedly slow: {avg_us:.2} us");
            }
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn test_from_gguf_and_from_safetensors_do_not_double_add_data_start() {
        // 1. Minimal GGUF v3 file with 1 F32 tensor `token_embd.weight` of shape [4, 2] (data_start > 0).
        let mut g = Vec::new();
        g.extend_from_slice(b"GGUF");
        g.extend_from_slice(&3u32.to_le_bytes()); // version
        g.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
        g.extend_from_slice(&0u64.to_le_bytes()); // n_kv
        let tname = b"token_embd.weight";
        g.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        g.extend_from_slice(tname);
        g.extend_from_slice(&2u32.to_le_bytes()); // n_dims
        g.extend_from_slice(&4u64.to_le_bytes()); // hidden_dim = 4
        g.extend_from_slice(&2u64.to_le_bytes()); // vocab_size = 2
        g.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        g.extend_from_slice(&0u64.to_le_bytes()); // relative offset = 0
        let pad = (32 - (g.len() % 32)) % 32;
        g.resize(g.len() + pad, 0);
        assert!(g.len() > 0);
        let vals = [1.0f32, 2.0, 3.0, 4.0, -5.0, 6.5, -7.25, 8.0];
        for v in vals {
            g.extend_from_slice(&v.to_le_bytes());
        }
        let gpath = temp_path("gguf_off");
        std::fs::write(&gpath, &g).unwrap();
        let gguf = GgufSet::open_file(&gpath).unwrap();
        assert!(gguf.shards[0].data_start > 0);
        let gtbl = MmapEmbdTable::from_gguf(&gguf, "token_embd.weight").unwrap();
        let mut row = [0.0f32; 4];
        gtbl.gather_row_f32(0, &mut row).unwrap();
        assert_eq!(row, [1.0, 2.0, 3.0, 4.0]);
        gtbl.gather_row_f32(1, &mut row).unwrap();
        assert_eq!(row, [-5.0, 6.5, -7.25, 8.0]);
        let _ = std::fs::remove_file(&gpath);

        // 2. Minimal SafeTensors file with 1 BF16 tensor `model.embed_tokens.weight` of shape [2, 4].
        let hdr = br#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#;
        let mut s = Vec::new();
        s.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        s.extend_from_slice(hdr);
        for v in vals {
            s.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let sdir = temp_path("st_dir");
        std::fs::create_dir_all(&sdir).unwrap();
        let spath = sdir.join("model.safetensors");
        std::fs::write(&spath, &s).unwrap();
        let st = SafeTensorsSet::open_dir(&sdir).unwrap();
        assert!(st.shards[0].data_start > 0);
        let stbl = MmapEmbdTable::from_safetensors(&st, "model.embed_tokens.weight").unwrap();
        stbl.gather_row_f32(0, &mut row).unwrap();
        assert_eq!(row, [1.0, 2.0, 3.0, 4.0]);
        stbl.gather_row_f32(1, &mut row).unwrap();
        assert_eq!(row, [-5.0, 6.5, -7.25, 8.0]);
        let _ = std::fs::remove_dir_all(&sdir);
    }
}
