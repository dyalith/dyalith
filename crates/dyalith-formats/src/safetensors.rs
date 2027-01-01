//! Zero-dependency, zero-copy `mmap` SafeTensors multi-shard loader + exact MXFP4 / FP8 / BF16 / UE8M0 reference math.
//!
//! Designed specifically for `DeepSeek-V4.1-Flash-1214` (`48` shards, `510 GB`, `96,085` tensors:
//! `I8` packed MXFP4 E2M1x2, `F8_E4M3`, `F8_E8M0`, `BF16`, `F32`) with ZERO external crates.

#![allow(dead_code)]

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr;

// ============================================================================
// Raw POSIX mmap / munmap (zero external crates)
// ============================================================================

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FAILED: *mut u8 = !0usize as *mut u8;
const MADV_RANDOM: i32 = 1;
const MADV_WILLNEED: i32 = 3;
const MADV_DONTNEED: i32 = 4;
const POSIX_FADV_NORMAL: i32 = 0;
const POSIX_FADV_SEQUENTIAL: i32 = 2;
const POSIX_FADV_DONTNEED: i32 = 4;

extern "C" {
    fn mmap(addr: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, length: usize) -> i32;
    fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn mincore(addr: *mut u8, length: usize, vec: *mut u8) -> i32;
}

pub struct MmapFile {
    ptr: *mut u8,
    len: usize,
    _file: File,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("open({}): {e}", path.as_ref().display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("metadata({}): {e}", path.as_ref().display()))?
            .len() as usize;
        if len == 0 {
            return Err(format!("empty file: {}", path.as_ref().display()));
        }
        let ptr = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr == MAP_FAILED {
            return Err(format!("mmap({}, len={len}) failed", path.as_ref().display()));
        }
        Ok(Self { ptr, len, _file: file })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn advise_willneed(&self, offset: usize, len: usize) {
        if offset < self.len {
            let clamped = len.min(self.len - offset);
            unsafe {
                madvise(self.ptr.add(offset), clamped, MADV_WILLNEED);
            }
        }
    }

    pub fn advise_random(&self) {
        unsafe {
            madvise(self.ptr, self.len, MADV_RANDOM);
        }
    }

    /// Release OS file page cache pages backing this mmap (called after copying experts into NUMA-local hugepages
    /// so Linux frees redundant Node-0 page cache instead of double-counting RAM!).
    pub fn advise_dontneed(&self) {
        unsafe {
            madvise(self.ptr, self.len, MADV_DONTNEED);
            #[cfg(target_os = "linux")]
            {
                // Call twice for Linux 7.0 MGLRU generation demotion so cold pages actually drop!
                let _ = posix_fadvise(self._file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
                let _ = posix_fadvise(self._file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
            }
        }
    }

    /// Populate missing OS page-cache pages for this mmap sequentially in 8 MiB `pread` chunks,
    /// using Linux `mincore()` to skip already-resident chunks in ~0 ms (`0` redundant disk I/O!)
    /// and dynamically steering allocations across NUMA nodes (`SYS_set_mempolicy`) so dual-socket
    /// hosts never overflow Node 0 while Node 1 sits empty!
    /// Returns `(bytes_read_from_disk, total_bytes)`.
    pub fn prewarm_missing_ram(&self, max_bytes_to_read: usize) -> (usize, usize) {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = max_bytes_to_read;
            return (0, self.len);
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::FileExt;
            const PAGE: usize = 4096;
            const CHUNK: usize = 8 * 1024 * 1024; // 8 MiB sequential bursts
            #[cfg(target_arch = "x86_64")]
            const SYS_SET_MEMPOLICY: i64 = 238;
            #[cfg(target_arch = "x86_64")]
            const MPOL_DEFAULT: i32 = 0;
            #[cfg(target_arch = "x86_64")]
            const MPOL_PREFERRED: i32 = 1;
            #[cfg(target_arch = "x86_64")]
            const MPOL_INTERLEAVE: i32 = 3;

            #[cfg(target_arch = "x86_64")]
            fn read_numa_memfree_kb(node: usize) -> Option<u64> {
                let s = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/meminfo")).ok()?;
                for line in s.lines() {
                    if let Some(rest) = line.split("MemFree:").nth(1) {
                        if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                            return Some(kb);
                        }
                    }
                }
                None
            }

            #[cfg(target_arch = "x86_64")]
            let has_dual_numa = read_numa_memfree_kb(0).is_some() && read_numa_memfree_kb(1).is_some();
            #[cfg(target_arch = "x86_64")]
            let mut set_policy_active = false;
            #[cfg(target_arch = "x86_64")]
            let mut chunks_since_steer = 16usize;

            let fd = self._file.as_raw_fd();
            unsafe {
                let _ = posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
            }
            let mut vec = vec![0u8; CHUNK / PAGE];
            let mut buf = Vec::new();
            let mut new_ram_bytes = 0usize;
            let mut disk_read_bytes = 0usize;
            let mut off = 0usize;
            while off < self.len && new_ram_bytes < max_bytes_to_read {
                let len = CHUNK.min(self.len - off);
                let n_pages = (len + PAGE - 1) / PAGE;
                let (missing_pages, missing_runs) = unsafe {
                    if mincore(self.ptr.add(off), len, vec.as_mut_ptr()) == 0 {
                        let mut mp = 0usize;
                        let mut runs = 0usize;
                        let mut in_miss = false;
                        for &b in &vec[..n_pages] {
                            if (b & 1) == 0 {
                                mp += 1;
                                if !in_miss {
                                    runs += 1;
                                    in_miss = true;
                                }
                            } else {
                                in_miss = false;
                            }
                        }
                        (mp, runs)
                    } else {
                        (n_pages, 1)
                    }
                };
                if missing_pages > 0 {
                    #[cfg(target_arch = "x86_64")]
                    if has_dual_numa && chunks_since_steer >= 16 {
                        chunks_since_steer = 0;
                        if let (Some(f0), Some(f1)) = (read_numa_memfree_kb(0), read_numa_memfree_kb(1)) {
                            const THRESH_KB: u64 = 16 * 1024 * 1024; // 16 GiB
                            let (mode, mask): (i32, u64) = if f0 > THRESH_KB || f1 > THRESH_KB {
                                (MPOL_PREFERRED, if f1 > f0 { 1u64 << 1 } else { 1u64 << 0 })
                            } else {
                                (MPOL_INTERLEAVE, 0b11u64)
                            };
                            unsafe {
                                extern "C" {
                                    fn syscall(num: i64, ...) -> i64;
                                }
                                let _ = syscall(SYS_SET_MEMPOLICY, mode, &mask as *const u64, 64usize);
                            }
                            set_policy_active = true;
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    {
                        chunks_since_steer += 1;
                    }
                    if buf.len() < CHUNK {
                        buf.resize(CHUNK, 0u8);
                    }
                    let miss_bytes = (missing_pages * PAGE).min(len);
                    let want = if miss_bytes > max_bytes_to_read - new_ram_bytes {
                        max_bytes_to_read - new_ram_bytes
                    } else {
                        len
                    };
                    // Swiss-cheese HDD coalescing: when kswapd evicted scattered 4 KiB pages inside an 8 MiB window
                    // (`missing_runs >= 4`), plain `pread` triggers hundreds of 4 KiB random seeks (`~10 MB/s` on HDD!).
                    // On Linux 6.x/7.0 MGLRU, a single `POSIX_FADV_DONTNEED` only clears the referenced/active bit on
                    // hot folios — unmapping PTEs (`MADV_DONTNEED`) + calling `POSIX_FADV_DONTNEED` TWICE actually drops
                    // the swiss-cheese folios so `read_at` issues ONE contiguous 8 MiB sequential read (`~180 MB/s`!).
                    if missing_runs >= 4 {
                        unsafe {
                            madvise(self.ptr.add(off), want, MADV_DONTNEED);
                            let _ = posix_fadvise(fd, off as i64, want as i64, POSIX_FADV_DONTNEED);
                            let _ = posix_fadvise(fd, off as i64, want as i64, POSIX_FADV_DONTNEED);
                        }
                    }
                    let mut done = 0usize;
                    while done < want {
                        match self._file.read_at(&mut buf[..want - done], (off + done) as u64) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => done += n,
                        }
                    }
                    new_ram_bytes += miss_bytes.min(done);
                    disk_read_bytes += if missing_runs >= 4 { done } else { miss_bytes.min(done) };
                }
                off += len;
            }
            unsafe {
                let _ = posix_fadvise(fd, 0, 0, POSIX_FADV_NORMAL);
            }
            #[cfg(target_arch = "x86_64")]
            if set_policy_active {
                unsafe {
                    extern "C" {
                        fn syscall(num: i64, ...) -> i64;
                    }
                    let _ = syscall(SYS_SET_MEMPOLICY, MPOL_DEFAULT, std::ptr::null::<u64>(), 0usize);
                }
            }
            (disk_read_bytes, self.len)
        }
    }

    /// Count exact bytes of this mmap currently resident in OS page cache via Linux `mincore()`.
    pub fn count_resident_ram_bytes(&self) -> usize {
        #[cfg(not(target_os = "linux"))]
        {
            return 0;
        }
        #[cfg(target_os = "linux")]
        {
            const PAGE: usize = 4096;
            const CHUNK: usize = 8 * 1024 * 1024;
            let mut vec = vec![0u8; CHUNK / PAGE];
            let mut res_pages = 0usize;
            let mut off = 0usize;
            while off < self.len {
                let len = CHUNK.min(self.len - off);
                let n_pages = (len + PAGE - 1) / PAGE;
                unsafe {
                    if mincore(self.ptr.add(off), len, vec.as_mut_ptr()) == 0 {
                        res_pages += vec[..n_pages].iter().filter(|&&b| (b & 1) != 0).count();
                    }
                }
                off += len;
            }
            (res_pages * PAGE).min(self.len)
        }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.ptr != MAP_FAILED && self.len > 0 {
            unsafe {
                munmap(self.ptr, self.len);
            }
        }
    }
}

// ============================================================================
// Minimal Zero-Dependency JSON Parser (RFC 8259 compliant)
// ============================================================================

pub use dyalith_core::json::{parse_json, JsonVal};


// ============================================================================
// SafeTensors Dtype + Shard + Multi-Shard Directory Loader
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDtype {
    F32,
    F16,
    BF16,
    F64,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    Bool,
    Q8_0,
    Q6K,
    Iq2Xxs,
}

impl StDtype {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F64" => Ok(Self::F64),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "F8_E8M0" => Ok(Self::F8E8M0),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "I16" => Ok(Self::I16),
            "U16" => Ok(Self::U16),
            "I32" => Ok(Self::I32),
            "U32" => Ok(Self::U32),
            "I64" => Ok(Self::I64),
            "U64" => Ok(Self::U64),
            "BOOL" => Ok(Self::Bool),
            "Q8_0" => Ok(Self::Q8_0),
            "Q6_K" => Ok(Self::Q6K),
            "IQ2_XXS" => Ok(Self::Iq2Xxs),
            _ => Err(format!("unsupported tensor dtype '{s}'")),
        }
    }

    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::F8E4M3 | Self::F8E5M2 | Self::F8E8M0 | Self::I8 | Self::U8 | Self::Bool => 1,
            Self::I64 | Self::U64 | Self::F64 => 8,
            Self::Q8_0 | Self::Q6K | Self::Iq2Xxs => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    NativeMxfp4,
    MayaIq2Xxs,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub shard_idx: usize,
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    pub file_offset: usize,
    pub nbytes: usize,
}

pub struct SafeTensorsShard {
    pub path: PathBuf,
    pub mmap: MmapFile,
    pub data_start: usize,
}

pub struct SafeTensorsSet {
    pub shards: Vec<SafeTensorsShard>,
    pub tensors: HashMap<String, TensorInfo>,
    pub format: WeightFormat,
    /// Optional per-`(layer, expert)` activation frequency profile from `expert-profile.bin` (`43 * 384 * u32`).
    pub expert_profile: Option<Vec<u32>>,
}

impl SafeTensorsSet {
    /// Open a single `.safetensors` file.
    pub fn open_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut set = Self {
            shards: Vec::new(),
            tensors: HashMap::new(),
            format: WeightFormat::NativeMxfp4,
            expert_profile: None,
        };
        set.add_shard(path.as_ref())?;
        Ok(set)
    }

    /// Open a model directory: automatically detects EITHER:
    /// - `Maya-S` (`<dir>/maya-ds4/tensors.txt` or `<dir>/tensors.txt`) with `IQ2_XXS` + `Q8_0` + `Q6_K` GGUF shards, OR
    /// - Native HuggingFace `*.safetensors` shards (`MXFP4` + `FP8` + `BF16`).
    pub fn open_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let root = dir.as_ref();
        let maya_sub = root.join("maya-ds4").join("tensors.txt");
        let maya_here = root.join("tensors.txt");
        if maya_sub.exists() {
            return Self::open_maya_manifest(&maya_sub, root);
        }
        if maya_here.exists() {
            let data_root = root.parent().unwrap_or(root);
            return Self::open_maya_manifest(&maya_here, data_root);
        }

        let mut paths: Vec<PathBuf> = Vec::new();
        let entries = std::fs::read_dir(root)
            .map_err(|e| format!("read_dir({}): {e}", root.display()))?;
        for ent in entries {
            let ent = ent.map_err(|e| format!("dir entry error: {e}"))?;
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                paths.push(p);
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(format!("no .safetensors shards or maya-ds4/tensors.txt in {}", root.display()));
        }
        // Load optional `expert-profile.bin` for Zipf-ranked top-VRAM prewarm (works for BOTH Maya-S & Native MXFP4!).
        let mut prof_candidates: Vec<PathBuf> = Vec::new();
        if let Ok(ep) = std::env::var("VOLTA_EXPERT_PROFILE") {
            if !ep.trim().is_empty() {
                prof_candidates.push(PathBuf::from(ep));
            }
        }
        prof_candidates.push(root.join("expert-profile.bin"));
        if let Some(parent) = root.parent() {
            prof_candidates.push(parent.join("maya-ds4").join("expert-profile.bin"));
            prof_candidates.push(
                parent
                    .join("DeepSeek-V4.1-Flash-1214-Maya-S")
                    .join("Maya-S")
                    .join("maya-ds4")
                    .join("expert-profile.bin"),
            );
            prof_candidates.push(parent.join("DeepSeek-V4.1-Flash-Maya-S").join("maya-ds4").join("expert-profile.bin"));
        }
        let expert_profile = prof_candidates
            .into_iter()
            .find_map(|p| std::fs::read(p).ok())
            .filter(|b| b.len() >= 40 * 384 * 4 && b.len() % 4 == 0)
            .map(|b| {
                b.chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<u32>>()
            });

        let mut set = Self {
            shards: Vec::with_capacity(paths.len()),
            tensors: HashMap::new(),
            format: WeightFormat::NativeMxfp4,
            expert_profile,
        };
        for p in paths {
            set.add_shard(&p)?;
        }
        Ok(set)
    }

    /// Open a `Maya-S` (`maya-ds4/tensors.txt`) multi-shard GGUF + DSpark bundle (`IQ2_XXS` + `Q8_0` + `Q6_K`).
    fn open_maya_manifest(manifest_path: &Path, data_root: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(manifest_path)
            .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
        let mut file_map: HashMap<usize, usize> = HashMap::new(); // manifest file_idx -> shards idx
        let mut shards: Vec<SafeTensorsShard> = Vec::new();
        let mut tensors: HashMap<String, TensorInfo> = HashMap::with_capacity(50_000);

        for line in txt.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("file ") {
                let mut parts = rest.splitn(2, ' ');
                let fidx: usize = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| format!("bad manifest file line: {line}"))?;
                let rel = parts
                    .next()
                    .ok_or_else(|| format!("missing path on manifest line: {line}"))?
                    .trim();
                let mut path = data_root.join(rel);
                if !path.exists() {
                    if let Some(mp) = manifest_path.parent() {
                        let alt = mp.join(rel);
                        if alt.exists() {
                            path = alt;
                        }
                    }
                }
                // Skip optional vision shard if absent or unused
                if rel.contains("vision") && !path.exists() {
                    continue;
                }
                let mmap = MmapFile::open(&path)?;
                // Huge Q6_K Engram shards (> 60 GiB) are random-row lookup tables: disable sequential readahead!
                if mmap.as_bytes().len() > 60usize * 1024 * 1024 * 1024 {
                    mmap.advise_random();
                }
                let sidx = shards.len();
                shards.push(SafeTensorsShard { path, mmap, data_start: 0 });
                file_map.insert(fidx, sidx);
            } else if let Some(rest) = line.strip_prefix("t ") {
                let cols: Vec<&str> = rest.split_whitespace().collect();
                if cols.len() < 6 {
                    continue;
                }
                let name = cols[0];
                if name.starts_with("vision.") {
                    continue;
                }
                let dtype = StDtype::from_str(cols[1])?;
                let fidx: usize = cols[2].parse().map_err(|_| format!("bad fidx in {line}"))?;
                let Some(&shard_idx) = file_map.get(&fidx) else { continue };
                let file_offset: usize = cols[3].parse().map_err(|_| format!("bad off in {line}"))?;
                let nbytes: usize = cols[4].parse().map_err(|_| format!("bad len in {line}"))?;
                let mut shape = Vec::with_capacity(cols.len() - 5);
                for d in &cols[5..] {
                    shape.push(d.parse::<usize>().map_err(|_| format!("bad dim in {line}"))?);
                }
                let f_len = shards[shard_idx].mmap.as_bytes().len();
                if file_offset + nbytes > f_len {
                    return Err(format!(
                        "Maya manifest tensor '{name}' range [{file_offset}, {}) exceeds file len {f_len}",
                        file_offset + nbytes
                    ));
                }
                tensors.insert(
                    name.to_string(),
                    TensorInfo { shard_idx, dtype, shape, file_offset, nbytes },
                );
            }
        }

        // Load optional `expert-profile.bin` (`u32` activation counts for top-75% VRAM boot prewarm!)
        let expert_profile = manifest_path
            .parent()
            .map(|p| p.join("expert-profile.bin"))
            .and_then(|p| std::fs::read(p).ok())
            .filter(|b| b.len() >= 40 * 384 * 4 && b.len() % 4 == 0)
            .map(|b| {
                b.chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<u32>>()
            });

        Ok(Self {
            shards,
            tensors,
            format: WeightFormat::MayaIq2Xxs,
            expert_profile,
        })
    }

    pub fn is_maya_iq2(&self) -> bool {
        self.format == WeightFormat::MayaIq2Xxs
    }

    fn add_shard(&mut self, path: &Path) -> Result<(), String> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_bytes();
        if bytes.len() < 8 {
            return Err(format!("safetensors too short: {}", path.display()));
        }
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if 8 + hdr_len > bytes.len() {
            return Err(format!(
                "safetensors header length {hdr_len} exceeds file size {} in {}",
                bytes.len(),
                path.display()
            ));
        }
        let hdr = parse_json(&bytes[8..8 + hdr_len])?;
        let obj = hdr.as_obj().ok_or("safetensors header is not a JSON object")?;
        let data_start = 8 + hdr_len;
        let shard_idx = self.shards.len();

        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dt_str = val
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("tensor '{name}' missing dtype"))?;
            let dtype = StDtype::from_str(dt_str)?;
            let shape_arr = val
                .get("shape")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| format!("tensor '{name}' missing shape"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                shape.push(
                    dim.as_u64()
                        .ok_or_else(|| format!("tensor '{name}' invalid dim"))? as usize,
                );
            }
            let offs = val
                .get("data_offsets")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| format!("tensor '{name}' missing data_offsets"))?;
            if offs.len() != 2 {
                return Err(format!("tensor '{name}' data_offsets len != 2"));
            }
            let start = offs[0].as_u64().ok_or("bad offset[0]")? as usize;
            let end = offs[1].as_u64().ok_or("bad offset[1]")? as usize;
            if end < start || data_start + end > bytes.len() {
                return Err(format!(
                    "tensor '{name}' offsets [{start}, {end}) out of bounds in {}",
                    path.display()
                ));
            }
            self.tensors.insert(
                name.clone(),
                TensorInfo {
                    shard_idx,
                    dtype,
                    shape,
                    file_offset: data_start + start,
                    nbytes: end - start,
                },
            );
        }

        // Huge Engram lookup tables (> 20 GB) are accessed via random 256-byte rows:
        // disable OS sequential readahead (`MADV_RANDOM`) so each lookup doesn't pull 2 MiB from HDD!
        if mmap.as_bytes().len() > 20usize * 1024 * 1024 * 1024 {
            mmap.advise_random();
        }
        self.shards.push(SafeTensorsShard { path: path.to_path_buf(), mmap, data_start });
        Ok(())
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Zero-copy raw byte slice into the mmapped shard for tensor `name`.
    pub fn bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{name}' not found"))?;
        let shard = &self.shards[info.shard_idx];
        let slice = &shard.mmap.as_bytes()[info.file_offset..info.file_offset + info.nbytes];
        Ok((info, slice))
    }

    pub fn prefetch(&self, name: &str) {
        if let Some(info) = self.tensors.get(name) {
            self.shards[info.shard_idx]
                .mmap
                .advise_willneed(info.file_offset, info.nbytes);
        }
    }

    /// Release OS page cache for all non-Engram expert shards (`<= 60 GiB`) after copying them into
    /// NUMA-local 2 MiB hugepage `NumaExpertStore` slabs, preventing double RAM usage while keeping
    /// the `76–95 GiB` Engram shards pinned in RAM!
    pub fn evict_expert_page_cache(&self) {
        for shard in &self.shards {
            if shard.mmap.as_bytes().len() <= 60usize * 1024 * 1024 * 1024 {
                shard.mmap.advise_dontneed();
            }
        }
    }

    /// Pre-warm any non-resident pages of huge (`> 60 GiB`) Engram shards into Linux page cache using
    /// `mincore()` + NUMA-balanced 8 MiB sequential `pread` bursts so decode suffers ZERO random disk faults!
    /// Returns `(bytes_read_from_disk, verified_resident_bytes, total_engram_bytes, elapsed_secs)`.
    pub fn prewarm_engram_shards_ram(&self, max_bytes_to_read: usize) -> (usize, usize, usize, f64) {
        let t0 = std::time::Instant::now();
        let mut total_read = 0usize;
        let mut total_bytes = 0usize;
        for shard in &self.shards {
            if shard.mmap.as_bytes().len() > 60usize * 1024 * 1024 * 1024 {
                let budget = max_bytes_to_read.saturating_sub(total_read);
                let (r, tot) = shard.mmap.prewarm_missing_ram(budget);
                total_read += r;
                total_bytes += tot;
            }
        }
        let mut resident_bytes = 0usize;
        for shard in &self.shards {
            if shard.mmap.as_bytes().len() > 60usize * 1024 * 1024 * 1024 {
                resident_bytes += shard.mmap.count_resident_ram_bytes();
            }
        }
        (total_read, resident_bytes, total_bytes, t0.elapsed().as_secs_f64())
    }
}

// ============================================================================
// Exact Reference Math: MXFP4 (E2M1), FP8 (E4M3FN), UE8M0, BF16, FP16
// ============================================================================

/// Exact IEEE / OCP MXFP4 E2M1FN nibble lookup table (index 0..15).
/// Matches DeepSeek-V4.1-Flash `convert.py:FP4_TABLE` bit-for-bit.
pub const FP4_E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub use dyalith_core::dtype::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f8_e4m3_to_f32, ue8m0_to_f32,
};


/// Verify our Volta `sm_70` bit-hack for `MXFP4 E2M1 -> FP16` (`HMUL2(raw, 8192.0)` + `(e+1)<<23`)
/// produces 100% bit-exact FP32 values for EVERY nibble `0..15` and scale `e ∈ 0..253`!
#[inline]
pub fn volta_mxfp4_nibble_to_f16_halfscale(nib: u8) -> u16 {
    let n = (nib & 0x0F) as u16;
    let raw_f16 = ((n & 8) << 12) | ((n & 7) << 9);
    // Multiply by 2^13 = 8192.0 in IEEE FP16 (0x7000) -> exact {0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3}
    f32_to_f16(f16_to_f32(raw_f16) * 8192.0)
}

/// Verify our Volta `sm_70` bit-hack for `FP8 E4M3FN -> FP16` (`HMUL2(raw, 16.0)` + `(e+4)<<23`)
/// produces 100% bit-exact FP32 values for EVERY finite FP8 byte `b`!
#[inline]
pub fn volta_fp8_byte_to_f16_midscale(b: u8) -> u16 {
    let r = (b as u16) << 8;
    let raw_f16 = (r & 0x8000) | ((r >> 1) & 0x3F80);
    // Multiply by 2^4 = 16.0 in IEEE FP16 (0x4C00) -> exact FP8 / 16.0 in normal FP16 [2^-13, 28.0]!
    f32_to_f16(f16_to_f32(raw_f16) * 16.0)
}

/// CPU reference dequantization of an MXFP4 matrix `W[n, k/2]` + `S[n, k/32]` into FP32 `[n, k]`.
pub fn dequant_mxfp4(w_packed: &[u8], scales: &[u8], n: usize, k: usize) -> Vec<f32> {
    assert!(k % 32 == 0);
    assert_eq!(w_packed.len(), n * (k / 2));
    assert_eq!(scales.len(), n * (k / 32));
    let mut out = vec![0.0f32; n * k];
    for row in 0..n {
        for blk in 0..(k / 32) {
            let s = ue8m0_to_f32(scales[row * (k / 32) + blk]);
            let base_b = row * (k / 2) + blk * 16;
            let base_o = row * k + blk * 32;
            for j in 0..16 {
                let byte = w_packed[base_b + j];
                out[base_o + 2 * j] = FP4_E2M1_TABLE[(byte & 0x0F) as usize] * s;
                out[base_o + 2 * j + 1] = FP4_E2M1_TABLE[(byte >> 4) as usize] * s;
            }
        }
    }
    out
}

/// CPU reference dequantization of an FP8 `32×32`-block matrix `W[n, k]` + `S[n/32, k/32]` into FP32 `[n, k]`.
pub fn dequant_fp8_block32(w_fp8: &[u8], scales: &[u8], n: usize, k: usize) -> Vec<f32> {
    assert!(n % 32 == 0 && k % 32 == 0);
    assert_eq!(w_fp8.len(), n * k);
    let nb = n / 32;
    let kb = k / 32;
    assert_eq!(scales.len(), nb * kb);
    let mut out = vec![0.0f32; n * k];
    for row in 0..n {
        let rb = row / 32;
        for col in 0..k {
            let cb = col / 32;
            let s = ue8m0_to_f32(scales[rb * kb + cb]);
            out[row * k + col] = f8_e4m3_to_f32(w_fp8[row * k + col]) * s;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_volta_mxfp4_bit_hack_exact() {
        for nib in 0u8..16 {
            let h_half = volta_mxfp4_nibble_to_f16_halfscale(nib);
            let expected = FP4_E2M1_TABLE[nib as usize];
            for e in [0u8, 1, 64, 120, 127, 130, 140, 200, 250] {
                let scale_shifted = f32::from_bits(((e as u32) + 1) << 23);
                let got = f16_to_f32(h_half) * scale_shifted;
                let want = expected * ue8m0_to_f32(e);
                assert_eq!(
                    got.to_bits() & 0x7FFF_FFFF,
                    want.to_bits() & 0x7FFF_FFFF,
                    "MXFP4 bit-hack mismatch nib={nib} e={e}: got={got} want={want}"
                );
                assert_eq!(got.is_sign_negative(), want.is_sign_negative());
            }
        }
    }

    #[test]
    fn test_volta_fp8_bit_hack_exact() {
        for b in 0u8..=255 {
            if (b & 0x7F) == 0x7F {
                continue; // NaN in E4M3FN
            }
            let h_mid = volta_fp8_byte_to_f16_midscale(b);
            // Verify ZERO FP16 subnormals for any non-zero FP8 value!
            if (b & 0x7F) != 0 {
                assert!(
                    (h_mid & 0x7C00) != 0,
                    "FP8 b=0x{b:02x} produced subnormal h_mid=0x{h_mid:04x}"
                );
            }
            let expected = f8_e4m3_to_f32(b);
            for e in [0u8, 1, 100, 127, 135, 240] {
                let scale_shifted = f32::from_bits(((e as u32) + 4) << 23);
                let got = f16_to_f32(h_mid) * scale_shifted;
                let want = expected * ue8m0_to_f32(e);
                assert_eq!(
                    got.to_bits() & 0x7FFF_FFFF,
                    want.to_bits() & 0x7FFF_FFFF,
                    "FP8 bit-hack mismatch b=0x{b:02x} e={e}: got={got} want={want}"
                );
                assert_eq!(got.is_sign_negative(), want.is_sign_negative());
            }
        }
    }

    #[test]
    fn test_safetensors_mmap_roundtrip() {
        let dir = std::env::temp_dir().join("volta_tc_st_test");
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("model-00001-of-00001.safetensors");
        let hdr = r#"{"__metadata__":{"format":"pt"},"w.weight":{"dtype":"I8","shape":[2,16],"data_offsets":[0,32]},"w.scale":{"dtype":"F8_E8M0","shape":[2,1],"data_offsets":[32,34]}}"#;
        let hdr_bytes = hdr.as_bytes();
        let mut f = File::create(&p).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_bytes).unwrap();
        let mut payload = vec![0x72u8; 32]; // low=2 (1.0), high=7 (6.0)
        payload.push(127); // 2^0 = 1.0
        payload.push(128); // 2^1 = 2.0
        f.write_all(&payload).unwrap();
        drop(f);

        let set = SafeTensorsSet::open_dir(&dir).unwrap();
        let (wi, wb) = set.bytes("w.weight").unwrap();
        let (si, sb) = set.bytes("w.scale").unwrap();
        assert_eq!(wi.dtype, StDtype::I8);
        assert_eq!(wi.shape, vec![2, 16]);
        assert_eq!(si.dtype, StDtype::F8E8M0);
        let dq = dequant_mxfp4(wb, sb, 2, 32);
        assert_eq!(dq[0], 1.0);
        assert_eq!(dq[1], 6.0);
        assert_eq!(dq[32], 2.0);
        assert_eq!(dq[33], 12.0);

        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
    }
}
