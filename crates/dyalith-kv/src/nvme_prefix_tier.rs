//! 3-Tier Content-Addressed Persistent Prefix Cache (`VRAM -> RAM -> NVMe`, `Tundra`/`BasinKV`).
//!
//! ## Scientific Lineage
//! - **`Tundra` / `BasinKV` 3-Tier Prefix Caching** (2025–2026) — spills reusable hybrid prefix
//!   snapshots (`DeltaNet` recurrent state + quantized `KV` blocks, e.g. `system + tools` prompts)
//!   across `VRAM -> RAM -> NVMe` with content-addressed hashes and crash-safe persistence.
//! - **A. P. Ershov** (1958), **V. M. Glushkov** (1962), and **L. V. Kantorovich** (1939/1948) —
//!   exact state-transition invariants and bounded-quota eviction. See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.
//!
//! ## Deterministic Binary Snapshot Format (`DYLNVME1`)
//! Fixed `104`-byte header (little-endian):
//! - `0..8`:   magic `b"DYLNVME1"`
//! - `8..12`:  format version `1u32`
//! - `12..44`: `model_fingerprint` (`[u8; 32]`, SHA-256)
//! - `44..76`: `token_prefix_hash` (`[u8; 32]`, domain-separated SHA-256 of model + tokens)
//! - `76..80`: `token_count` (`u32`)
//! - `80..84`: `deltanet_layer_count` (`u32`)
//! - `84..88`: `kv_block_count` (`u32`)
//! - `88..96`: `payload_len` (`u64`)
//! - `96..100`: `crc32` (`u32`, IEEE 802.3 CRC-32 over header `[0..96]` and full payload)
//! - `100..104`: `reserved` (`0u32`)
//!
//! Writes are atomic (`tmp` file in `root_dir` + `sync_all()` + `rename()`).

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::radix_hybrid_cache::{DeltaNetLayerSnapshot, DeltaNetStateSnapshot};

/// Fixed 8-byte magic identifying `Dyalith` NVMe prefix snapshot files.
pub const NVME_PREFIX_MAGIC: &[u8; 8] = b"DYLNVME1";

/// Current binary format version.
pub const NVME_PREFIX_VERSION: u32 = 1;

/// Fixed byte length of the serialized header.
pub const NVME_PREFIX_HEADER_BYTES: usize = 104;

/// File extension used for snapshot files inside `root_dir`.
pub const NVME_PREFIX_EXT: &str = "dylkv";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Pure-`std` IEEE 802.3 CRC-32 checksum.
pub fn crc32_ieee(slices: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &data in slices {
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    !crc
}

/// Pure-`std` FIPS 180-4 SHA-256 digest (used for `model_fingerprint` and `token_prefix_hash`).
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, &word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Derive a deterministic 32-byte model fingerprint from a canonical checkpoint descriptor string.
pub fn model_fingerprint_from_str(id: &str) -> [u8; 32] {
    sha256_bytes(id.as_bytes())
}

/// Compute the content-addressed token prefix hash binding `(model_fingerprint, tokens)`.
pub fn compute_token_prefix_hash(model_fingerprint: &[u8; 32], tokens: &[u32]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(8 + 32 + 4 + tokens.len() * 4);
    buf.extend_from_slice(b"DYLPREF1");
    buf.extend_from_slice(model_fingerprint);
    buf.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for &t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    sha256_bytes(&buf)
}

fn hex_encode_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

/// Storage tier currently holding a prefix snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierLocation {
    Vram,
    Ram,
    Nvme,
}

/// One serialized quantized KV block payload belonging to a prefix snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SerializedKvBlock {
    pub block_id: u64,
    pub token_count: u32,
    pub data: Vec<u8>,
}

/// Complete hybrid prefix snapshot stored across the 3-tier cache.
#[derive(Debug, Clone, PartialEq)]
pub struct PersistentPrefixSnapshot {
    pub tokens: Vec<u32>,
    pub deltanet_state: DeltaNetStateSnapshot,
    pub kv_blocks: Vec<SerializedKvBlock>,
}

impl PersistentPrefixSnapshot {
    /// Approximate raw payload byte size.
    pub fn payload_byte_len(&self) -> usize {
        let kv_bytes: usize = self.kv_blocks.iter().map(|b| 20 + b.data.len()).sum();
        let dn_bytes: usize = self
            .deltanet_state
            .layers
            .iter()
            .map(|l| 8 + (l.conv_state.len() + l.ssm_state.len()) * 4)
            .sum();
        self.tokens.len() * 4 + dn_bytes + kv_bytes
    }
}

/// Structured error returned by [`NvmePrefixTier`].
#[derive(Debug)]
pub enum NvmeTierError {
    Io(io::Error),
    TruncatedFile,
    BadMagic,
    UnsupportedVersion(u32),
    ModelFingerprintMismatch,
    PrefixHashMismatch,
    ChecksumMismatch { expected: u32, actual: u32 },
    MalformedPayload(String),
    QuotaExceeded { entry_bytes: u64, max_disk_bytes: u64 },
    NotFound,
}

impl fmt::Display for NvmeTierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "IO error: {e}"),
            Self::TruncatedFile => write!(f, "snapshot file is truncated"),
            Self::BadMagic => write!(f, "invalid snapshot magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported snapshot version {v}"),
            Self::ModelFingerprintMismatch => write!(f, "model_fingerprint mismatch"),
            Self::PrefixHashMismatch => write!(f, "token_prefix_hash mismatch"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, "CRC32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")
            }
            Self::MalformedPayload(msg) => write!(f, "malformed payload: {msg}"),
            Self::QuotaExceeded { entry_bytes, max_disk_bytes } => write!(
                f,
                "snapshot size {entry_bytes} exceeds max_disk_bytes {max_disk_bytes}"
            ),
            Self::NotFound => write!(f, "prefix snapshot not found"),
        }
    }
}

impl std::error::Error for NvmeTierError {}

impl From<io::Error> for NvmeTierError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Encode a snapshot into the deterministic `DYLNVME1` binary format.
pub fn encode_snapshot(
    model_fingerprint: &[u8; 32],
    snapshot: &PersistentPrefixSnapshot,
) -> Result<( [u8; 32], Vec<u8> ), NvmeTierError> {
    let prefix_hash = compute_token_prefix_hash(model_fingerprint, &snapshot.tokens);
    let mut payload = Vec::with_capacity(snapshot.payload_byte_len());
    for &t in &snapshot.tokens {
        payload.extend_from_slice(&t.to_le_bytes());
    }
    for layer in &snapshot.deltanet_state.layers {
        let conv_len = u32::try_from(layer.conv_state.len())
            .map_err(|_| NvmeTierError::MalformedPayload("conv_state too large".to_string()))?;
        let ssm_len = u32::try_from(layer.ssm_state.len())
            .map_err(|_| NvmeTierError::MalformedPayload("ssm_state too large".to_string()))?;
        payload.extend_from_slice(&conv_len.to_le_bytes());
        payload.extend_from_slice(&ssm_len.to_le_bytes());
        for &v in &layer.conv_state {
            payload.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &layer.ssm_state {
            payload.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    for blk in &snapshot.kv_blocks {
        payload.extend_from_slice(&blk.block_id.to_le_bytes());
        payload.extend_from_slice(&blk.token_count.to_le_bytes());
        payload.extend_from_slice(&(blk.data.len() as u64).to_le_bytes());
        payload.extend_from_slice(&blk.data);
    }

    let tok_cnt = u32::try_from(snapshot.tokens.len())
        .map_err(|_| NvmeTierError::MalformedPayload("token_count overflow".to_string()))?;
    let dn_cnt = u32::try_from(snapshot.deltanet_state.layers.len())
        .map_err(|_| NvmeTierError::MalformedPayload("deltanet_layer_count overflow".to_string()))?;
    let kv_cnt = u32::try_from(snapshot.kv_blocks.len())
        .map_err(|_| NvmeTierError::MalformedPayload("kv_block_count overflow".to_string()))?;

    let mut header = [0u8; NVME_PREFIX_HEADER_BYTES];
    header[0..8].copy_from_slice(NVME_PREFIX_MAGIC);
    header[8..12].copy_from_slice(&NVME_PREFIX_VERSION.to_le_bytes());
    header[12..44].copy_from_slice(model_fingerprint);
    header[44..76].copy_from_slice(&prefix_hash);
    header[76..80].copy_from_slice(&tok_cnt.to_le_bytes());
    header[80..84].copy_from_slice(&dn_cnt.to_le_bytes());
    header[84..88].copy_from_slice(&kv_cnt.to_le_bytes());
    header[88..96].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    let crc = crc32_ieee(&[&header[0..96], &payload]);
    header[96..100].copy_from_slice(&crc.to_le_bytes());

    let mut out = Vec::with_capacity(NVME_PREFIX_HEADER_BYTES + payload.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(&payload);
    Ok((prefix_hash, out))
}

/// Strictly decode and verify a `DYLNVME1` byte image.
pub fn decode_snapshot(
    bytes: &[u8],
    expected_model_fingerprint: &[u8; 32],
    expected_prefix_hash: Option<&[u8; 32]>,
) -> Result<([u8; 32], PersistentPrefixSnapshot), NvmeTierError> {
    if bytes.len() < NVME_PREFIX_HEADER_BYTES {
        return Err(NvmeTierError::TruncatedFile);
    }
    if &bytes[0..8] != NVME_PREFIX_MAGIC {
        return Err(NvmeTierError::BadMagic);
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != NVME_PREFIX_VERSION {
        return Err(NvmeTierError::UnsupportedVersion(version));
    }
    let mut fp = [0u8; 32];
    fp.copy_from_slice(&bytes[12..44]);
    if &fp != expected_model_fingerprint {
        return Err(NvmeTierError::ModelFingerprintMismatch);
    }
    let mut stored_hash = [0u8; 32];
    stored_hash.copy_from_slice(&bytes[44..76]);
    if let Some(exp) = expected_prefix_hash {
        if &stored_hash != exp {
            return Err(NvmeTierError::PrefixHashMismatch);
        }
    }

    let tok_cnt = u32::from_le_bytes(bytes[76..80].try_into().unwrap()) as usize;
    let dn_cnt = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
    let kv_cnt = u32::from_le_bytes(bytes[84..88].try_into().unwrap()) as usize;
    let payload_len = u64::from_le_bytes(bytes[88..96].try_into().unwrap()) as usize;
    let expected_crc = u32::from_le_bytes(bytes[96..100].try_into().unwrap());
    let reserved = u32::from_le_bytes(bytes[100..104].try_into().unwrap());
    if reserved != 0 {
        return Err(NvmeTierError::MalformedPayload("non-zero reserved header field".to_string()));
    }

    let payload = &bytes[NVME_PREFIX_HEADER_BYTES..];
    if payload.len() != payload_len {
        return Err(NvmeTierError::TruncatedFile);
    }
    let actual_crc = crc32_ieee(&[&bytes[0..96], payload]);
    if actual_crc != expected_crc {
        return Err(NvmeTierError::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let mut off = 0usize;
    let read_u32 = |off: &mut usize| -> Result<u32, NvmeTierError> {
        let end = off.checked_add(4).ok_or(NvmeTierError::TruncatedFile)?;
        if end > payload.len() {
            return Err(NvmeTierError::TruncatedFile);
        }
        let v = u32::from_le_bytes(payload[*off..end].try_into().unwrap());
        *off = end;
        Ok(v)
    };
    let read_u64 = |off: &mut usize| -> Result<u64, NvmeTierError> {
        let end = off.checked_add(8).ok_or(NvmeTierError::TruncatedFile)?;
        if end > payload.len() {
            return Err(NvmeTierError::TruncatedFile);
        }
        let v = u64::from_le_bytes(payload[*off..end].try_into().unwrap());
        *off = end;
        Ok(v)
    };

    let mut tokens = Vec::with_capacity(tok_cnt);
    for _ in 0..tok_cnt {
        tokens.push(read_u32(&mut off)?);
    }
    let recomputed = compute_token_prefix_hash(&fp, &tokens);
    if recomputed != stored_hash {
        return Err(NvmeTierError::PrefixHashMismatch);
    }

    let mut layers = Vec::with_capacity(dn_cnt);
    for _ in 0..dn_cnt {
        let conv_len = read_u32(&mut off)? as usize;
        let ssm_len = read_u32(&mut off)? as usize;
        let mut conv_state = Vec::with_capacity(conv_len);
        for _ in 0..conv_len {
            conv_state.push(f32::from_bits(read_u32(&mut off)?));
        }
        let mut ssm_state = Vec::with_capacity(ssm_len);
        for _ in 0..ssm_len {
            ssm_state.push(f32::from_bits(read_u32(&mut off)?));
        }
        layers.push(DeltaNetLayerSnapshot::new(conv_state, ssm_state));
    }

    let mut kv_blocks = Vec::with_capacity(kv_cnt);
    for _ in 0..kv_cnt {
        let block_id = read_u64(&mut off)?;
        let token_count = read_u32(&mut off)?;
        let data_len = read_u64(&mut off)? as usize;
        let end = off.checked_add(data_len).ok_or(NvmeTierError::TruncatedFile)?;
        if end > payload.len() {
            return Err(NvmeTierError::TruncatedFile);
        }
        let data = payload[off..end].to_vec();
        off = end;
        kv_blocks.push(SerializedKvBlock { block_id, token_count, data });
    }

    if off != payload.len() {
        return Err(NvmeTierError::MalformedPayload("trailing bytes in payload".to_string()));
    }

    Ok((
        stored_hash,
        PersistentPrefixSnapshot {
            tokens,
            deltanet_state: DeltaNetStateSnapshot::new(layers),
            kv_blocks,
        },
    ))
}

/// Configuration for [`NvmePrefixTier`].
#[derive(Debug, Clone)]
pub struct NvmePrefixTierConfig {
    pub root_dir: PathBuf,
    pub max_disk_bytes: u64,
    pub ram_budget_bytes: usize,
    pub model_fingerprint: [u8; 32],
}

#[derive(Debug, Clone)]
struct RamEntry {
    snapshot: PersistentPrefixSnapshot,
    bytes: usize,
    last_access_tick: u64,
}

#[derive(Debug, Clone)]
struct DiskEntry {
    path: PathBuf,
    bytes: u64,
    last_access_tick: u64,
}

/// Telemetry snapshot for [`NvmePrefixTier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvmeTierStats {
    pub ram_entries: usize,
    pub ram_bytes: usize,
    pub disk_entries: usize,
    pub disk_bytes: u64,
    pub ram_hits: u64,
    pub disk_hits: u64,
    pub misses: u64,
    pub ram_evictions: u64,
    pub disk_evictions: u64,
    pub rejected_on_scan: u64,
}

/// 3-tier content-addressed persistent prefix cache (`VRAM -> RAM -> NVMe`).
pub struct NvmePrefixTier {
    cfg: NvmePrefixTierConfig,
    ram: HashMap<[u8; 32], RamEntry>,
    disk: HashMap<[u8; 32], DiskEntry>,
    ram_bytes: usize,
    disk_bytes: u64,
    tick: u64,
    ram_hits: u64,
    disk_hits: u64,
    misses: u64,
    ram_evictions: u64,
    disk_evictions: u64,
    rejected_on_scan: u64,
}

impl NvmePrefixTier {
    /// Open (or create) an NVMe prefix tier directory and index all valid matching snapshots.
    pub fn open(cfg: NvmePrefixTierConfig) -> Result<Self, NvmeTierError> {
        fs::create_dir_all(&cfg.root_dir)?;
        let mut tier = Self {
            cfg,
            ram: HashMap::new(),
            disk: HashMap::new(),
            ram_bytes: 0,
            disk_bytes: 0,
            tick: 0,
            ram_hits: 0,
            disk_hits: 0,
            misses: 0,
            ram_evictions: 0,
            disk_evictions: 0,
            rejected_on_scan: 0,
        };
        tier.scan_existing()?;
        Ok(tier)
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn snapshot_path(&self, hash: &[u8; 32]) -> PathBuf {
        self.cfg
            .root_dir
            .join(format!("{}.{NVME_PREFIX_EXT}", hex_encode_32(hash)))
    }

    fn scan_existing(&mut self) -> Result<(), NvmeTierError> {
        let mut entries: Vec<PathBuf> = Vec::new();
        for dent in fs::read_dir(&self.cfg.root_dir)? {
            let p = dent?.path();
            if p.extension().and_then(|e| e.to_str()) == Some(NVME_PREFIX_EXT) {
                entries.push(p);
            }
        }
        entries.sort();
        for path in entries {
            let Ok(raw) = fs::read(&path) else {
                self.rejected_on_scan += 1;
                continue;
            };
            match decode_snapshot(&raw, &self.cfg.model_fingerprint, None) {
                Ok((hash, _)) => {
                    let bytes = raw.len() as u64;
                    let tick = self.next_tick();
                    if let Some(prev) = self.disk.insert(
                        hash,
                        DiskEntry { path, bytes, last_access_tick: tick },
                    ) {
                        self.disk_bytes = self.disk_bytes.saturating_sub(prev.bytes);
                    }
                    self.disk_bytes = self.disk_bytes.saturating_add(bytes);
                }
                Err(_) => {
                    self.rejected_on_scan += 1;
                }
            }
        }
        Ok(())
    }

    /// Persist a snapshot atomically (`tmp + sync_all + rename`) to NVMe and stage it in RAM.
    pub fn save_snapshot(
        &mut self,
        snapshot: PersistentPrefixSnapshot,
    ) -> Result<[u8; 32], NvmeTierError> {
        let (hash, encoded) = encode_snapshot(&self.cfg.model_fingerprint, &snapshot)?;
        let file_bytes = encoded.len() as u64;
        if self.cfg.max_disk_bytes > 0 && file_bytes > self.cfg.max_disk_bytes {
            return Err(NvmeTierError::QuotaExceeded {
                entry_bytes: file_bytes,
                max_disk_bytes: self.cfg.max_disk_bytes,
            });
        }

        // Evict LRU disk entries until the new snapshot fits under `max_disk_bytes`.
        let existing_bytes = self.disk.get(&hash).map_or(0, |e| e.bytes);
        if self.cfg.max_disk_bytes > 0 {
            let target = self.cfg.max_disk_bytes.saturating_sub(file_bytes);
            while self.disk_bytes.saturating_sub(existing_bytes) > target {
                if !self.evict_one_disk_lru(Some(&hash)) {
                    break;
                }
            }
        }

        let final_path = self.snapshot_path(&hash);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.cfg.root_dir.join(format!(
            ".{}.{}.{seq}.tmp",
            hex_encode_32(&hash),
            std::process::id()
        ));
        write_atomic(&tmp_path, &final_path, &encoded)?;

        let tick = self.next_tick();
        if let Some(prev) = self.disk.insert(
            hash,
            DiskEntry { path: final_path, bytes: file_bytes, last_access_tick: tick },
        ) {
            self.disk_bytes = self.disk_bytes.saturating_sub(prev.bytes);
        }
        self.disk_bytes = self.disk_bytes.saturating_add(file_bytes);

        self.insert_ram(hash, snapshot, tick);
        Ok(hash)
    }

    fn insert_ram(&mut self, hash: [u8; 32], snapshot: PersistentPrefixSnapshot, tick: u64) {
        if self.cfg.ram_budget_bytes == 0 {
            return;
        }
        let bytes = snapshot.payload_byte_len();
        if bytes > self.cfg.ram_budget_bytes {
            return;
        }
        if let Some(prev) = self.ram.remove(&hash) {
            self.ram_bytes = self.ram_bytes.saturating_sub(prev.bytes);
        }
        while self.ram_bytes + bytes > self.cfg.ram_budget_bytes {
            if !self.evict_one_ram_lru() {
                break;
            }
        }
        self.ram.insert(hash, RamEntry { snapshot, bytes, last_access_tick: tick });
        self.ram_bytes += bytes;
    }

    fn evict_one_ram_lru(&mut self) -> bool {
        let victim = self
            .ram
            .iter()
            .min_by_key(|(_, e)| e.last_access_tick)
            .map(|(k, _)| *k);
        let Some(key) = victim else {
            return false;
        };
        if let Some(removed) = self.ram.remove(&key) {
            self.ram_bytes = self.ram_bytes.saturating_sub(removed.bytes);
            self.ram_evictions += 1;
            true
        } else {
            false
        }
    }

    fn evict_one_disk_lru(&mut self, skip: Option<&[u8; 32]>) -> bool {
        let victim = self
            .disk
            .iter()
            .filter(|(k, _)| skip != Some(*k))
            .min_by_key(|(_, e)| e.last_access_tick)
            .map(|(k, _)| *k);
        let Some(key) = victim else {
            return false;
        };
        if let Some(removed) = self.disk.remove(&key) {
            self.disk_bytes = self.disk_bytes.saturating_sub(removed.bytes);
            let _ = fs::remove_file(&removed.path);
            self.disk_evictions += 1;
            true
        } else {
            false
        }
    }

    /// Demote an entry from RAM to NVMe-only (keeps it persisted on disk).
    pub fn demote_ram_to_nvme(&mut self, hash: &[u8; 32]) -> bool {
        if let Some(removed) = self.ram.remove(hash) {
            self.ram_bytes = self.ram_bytes.saturating_sub(removed.bytes);
            self.ram_evictions += 1;
            true
        } else {
            false
        }
    }

    /// Load a prefix snapshot by its content hash, promoting from NVMe to RAM on a disk hit.
    pub fn load_snapshot(
        &mut self,
        hash: &[u8; 32],
    ) -> Result<(TierLocation, PersistentPrefixSnapshot), NvmeTierError> {
        let tick = self.next_tick();
        if let Some(entry) = self.ram.get_mut(hash) {
            entry.last_access_tick = tick;
            if let Some(d) = self.disk.get_mut(hash) {
                d.last_access_tick = tick;
            }
            self.ram_hits += 1;
            return Ok((TierLocation::Ram, entry.snapshot.clone()));
        }

        let path = self.disk.get(hash).map(|e| e.path.clone()).unwrap_or_else(|| self.snapshot_path(hash));
        if !path.exists() {
            self.misses += 1;
            return Err(NvmeTierError::NotFound);
        }
        let raw = fs::read(&path)?;
        let (decoded_hash, snapshot) = decode_snapshot(&raw, &self.cfg.model_fingerprint, Some(hash))?;
        if let Some(d) = self.disk.get_mut(&decoded_hash) {
            d.last_access_tick = tick;
        }
        self.disk_hits += 1;
        self.insert_ram(decoded_hash, snapshot.clone(), tick);
        Ok((TierLocation::Nvme, snapshot))
    }

    /// Load a snapshot directly by token prefix (hashes with `model_fingerprint`).
    pub fn load_by_tokens(
        &mut self,
        tokens: &[u32],
    ) -> Result<(TierLocation, PersistentPrefixSnapshot), NvmeTierError> {
        let hash = compute_token_prefix_hash(&self.cfg.model_fingerprint, tokens);
        self.load_snapshot(&hash)
    }

    /// Load and validate an arbitrary snapshot file path directly (for corruption/foreign tests).
    pub fn verify_file(&self, path: &Path) -> Result<([u8; 32], PersistentPrefixSnapshot), NvmeTierError> {
        let raw = fs::read(path)?;
        decode_snapshot(&raw, &self.cfg.model_fingerprint, None)
    }

    #[inline]
    pub fn snapshot_file_path(&self, hash: &[u8; 32]) -> PathBuf {
        self.snapshot_path(hash)
    }

    #[inline]
    pub fn contains_on_disk(&self, hash: &[u8; 32]) -> bool {
        self.disk.contains_key(hash)
    }

    pub fn stats(&self) -> NvmeTierStats {
        NvmeTierStats {
            ram_entries: self.ram.len(),
            ram_bytes: self.ram_bytes,
            disk_entries: self.disk.len(),
            disk_bytes: self.disk_bytes,
            ram_hits: self.ram_hits,
            disk_hits: self.disk_hits,
            misses: self.misses,
            ram_evictions: self.ram_evictions,
            disk_evictions: self.disk_evictions,
            rejected_on_scan: self.rejected_on_scan,
        }
    }
}

fn write_atomic(tmp_path: &Path, final_path: &Path, data: &[u8]) -> io::Result<()> {
    let write_res = (|| {
        let mut f = File::create(tmp_path)?;
        f.write_all(data)?;
        f.sync_all()?;
        Ok::<(), io::Error>(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(tmp_path);
        return Err(e);
    }
    if let Err(e) = fs::rename(tmp_path, final_path) {
        let _ = fs::remove_file(tmp_path);
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "dyalith_nvme_tier_test_{label}_{}_{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_snap(tokens: Vec<u32>, seed: f32) -> PersistentPrefixSnapshot {
        let dn = DeltaNetStateSnapshot::new(vec![
            DeltaNetLayerSnapshot::new(vec![seed, seed + 0.5, -seed], vec![seed * 2.0, 1.25]),
            DeltaNetLayerSnapshot::new(vec![seed - 1.0], vec![0.125, -0.75, 3.5]),
        ]);
        let kv = vec![
            SerializedKvBlock { block_id: 7, token_count: 16, data: vec![0xA5; 64] },
            SerializedKvBlock { block_id: 8, token_count: 16, data: vec![0x5A; 64] },
        ];
        PersistentPrefixSnapshot { tokens, deltanet_state: dn, kv_blocks: kv }
    }

    #[test]
    fn test_nvme_tier_save_restart_reload_bit_exact() {
        let tmp = TempDirGuard::new("roundtrip");
        let fp = model_fingerprint_from_str("qwen3.5-35b-a3b-q4km");
        let snap = make_snap(vec![1, 42, 99, 1024, 2048], 1.75);

        let hash = {
            let mut tier = NvmePrefixTier::open(NvmePrefixTierConfig {
                root_dir: tmp.0.clone(),
                max_disk_bytes: 1024 * 1024,
                ram_budget_bytes: 1024 * 1024,
                model_fingerprint: fp,
            })
            .unwrap();
            let h = tier.save_snapshot(snap.clone()).unwrap();
            let (loc, got) = tier.load_snapshot(&h).unwrap();
            assert_eq!(loc, TierLocation::Ram);
            assert_eq!(got, snap);
            h
        };

        // Simulate full process restart by reopening from disk.
        let mut restarted = NvmePrefixTier::open(NvmePrefixTierConfig {
            root_dir: tmp.0.clone(),
            max_disk_bytes: 1024 * 1024,
            ram_budget_bytes: 1024 * 1024,
            model_fingerprint: fp,
        })
        .unwrap();
        assert!(restarted.contains_on_disk(&hash));
        let (loc, loaded) = restarted.load_by_tokens(&snap.tokens).unwrap();
        assert_eq!(loc, TierLocation::Nvme);
        // Compare f32 bit patterns strictly.
        assert_eq!(loaded.tokens, snap.tokens);
        assert_eq!(loaded.kv_blocks, snap.kv_blocks);
        for (la, lb) in loaded
            .deltanet_state
            .layers
            .iter()
            .zip(snap.deltanet_state.layers.iter())
        {
            for (&a, &b) in la.conv_state.iter().zip(lb.conv_state.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (&a, &b) in la.ssm_state.iter().zip(lb.ssm_state.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn test_nvme_tier_rejects_corrupt_and_foreign_files() {
        let tmp = TempDirGuard::new("corrupt");
        let fp = model_fingerprint_from_str("model-a");
        let other_fp = model_fingerprint_from_str("model-b");
        let snap = make_snap(vec![10, 20, 30], 0.5);

        let mut tier = NvmePrefixTier::open(NvmePrefixTierConfig {
            root_dir: tmp.0.clone(),
            max_disk_bytes: 1024 * 1024,
            ram_budget_bytes: 0,
            model_fingerprint: fp,
        })
        .unwrap();
        let hash = tier.save_snapshot(snap).unwrap();
        let path = tier.snapshot_file_path(&hash);

        // Foreign model fingerprint must be rejected.
        let other_tier = NvmePrefixTier::open(NvmePrefixTierConfig {
            root_dir: tmp.0.clone(),
            max_disk_bytes: 1024 * 1024,
            ram_budget_bytes: 0,
            model_fingerprint: other_fp,
        })
        .unwrap();
        assert_eq!(other_tier.stats().disk_entries, 0);
        assert_eq!(other_tier.stats().rejected_on_scan, 1);
        assert!(matches!(
            other_tier.verify_file(&path),
            Err(NvmeTierError::ModelFingerprintMismatch)
        ));

        // Flip 1 byte in the payload and verify CRC32 rejection.
        let mut bytes = fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            tier.load_snapshot(&hash),
            Err(NvmeTierError::ChecksumMismatch { .. })
        ));

        // Truncate file and verify rejection.
        bytes.truncate(40);
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            tier.load_snapshot(&hash),
            Err(NvmeTierError::TruncatedFile)
        ));
    }

    #[test]
    fn test_nvme_tier_quota_lru_eviction() {
        let tmp = TempDirGuard::new("evict");
        let fp = model_fingerprint_from_str("evict-model");
        let s1 = make_snap(vec![1, 1], 1.0);
        let s2 = make_snap(vec![2, 2], 2.0);
        let s3 = make_snap(vec![3, 3], 3.0);
        let (_, enc1) = encode_snapshot(&fp, &s1).unwrap();
        let file_sz = enc1.len() as u64;

        // Quota fits exactly 2 snapshots.
        let mut tier = NvmePrefixTier::open(NvmePrefixTierConfig {
            root_dir: tmp.0.clone(),
            max_disk_bytes: file_sz * 2,
            ram_budget_bytes: 0,
            model_fingerprint: fp,
        })
        .unwrap();
        let h1 = tier.save_snapshot(s1).unwrap();
        let h2 = tier.save_snapshot(s2).unwrap();
        // Touch h1 so h2 becomes LRU.
        let _ = tier.load_snapshot(&h1).unwrap();
        let h3 = tier.save_snapshot(s3).unwrap();

        assert!(tier.contains_on_disk(&h1));
        assert!(!tier.contains_on_disk(&h2));
        assert!(tier.contains_on_disk(&h3));
        assert_eq!(tier.stats().disk_evictions, 1);
        assert!(tier.stats().disk_bytes <= file_sz * 2);
        assert!(!tier.snapshot_file_path(&h2).exists());
    }
}
