//! Portable `.brain` (`VTBRN001`) SHA-256 Verified KV-Cache Container (`std`-only, ZERO external crates).
//!
//! Enables instant persistence, sharing, and hot-switching of warm `DeepSeek-V4.1-Flash` KV states
//! (up to `1M–10M` context) across restarts and across different TP topologies (`TP = 1, 2, 4`):
//! - **Exact `VTBRN001` binary wire format**:
//!   - 128-byte little-endian header: magic (`"VTBRN001"`), version (`1`), flags, `kv_format`
//!     (`fp16`/`int8`/`fp4`/`turboquant`), `num_layers`, `num_win_layers`, `window_len`,
//!     committed `pos`, `created_unix`, `yarn_factor_bits`, 32-byte `model_fingerprint`,
//!     `compress_lens[4]`, `meta_json_len`.
//!   - Exact payload sections: optional UTF-8 metadata JSON, `token_ids[pos]`, compact live SWA
//!     sliding windows (`num_win_layers × min(pos, 128) × 512 × FP16` = max `5.5 MiB`),
//!     `3` ratio-2 compressor partial states, `4` compressed KV banks (native `fp4` `288 B/slot`,
//!     `turboquant` `260 B/slot`, `int8` `516 B/slot`, or `fp16` `1024 B/slot`), and `4` TP-portable
//!     canonical-order `index_k` banks (`68 B/slot` MXFP4 or `256 B/slot` FP16).
//!   - Trailing 32-byte FIPS 180-4 SHA-256 digest covering every preceding byte (strict integrity +
//!     model/format/YaRN fingerprint check on load!).

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use dyalith_spec::kv_layout::{
    HEAD_DIM, INDEX_HEAD_DIM, KV_SOURCE_RATIOS, TOTAL_LAYERS, WINDOW_RING_CAP, WINDOW_SIZE,
};
use dyalith_config::maya_config::{is_maya_iq2_dir, json_quote, KvFormat, MayaConfig};

pub const BRAIN_MAGIC: [u8; 8] = *b"VTBRN001";
pub const BRAIN_VERSION: u32 = 1;
pub const BRAIN_HEADER_BYTES: usize = 128;
pub const BRAIN_SHA256_BYTES: usize = 32;
pub const COMP_STATE_BYTES: usize = 2 * HEAD_DIM * 4; // 4096 B

pub const BRAIN_FLAG_HAS_MTP_WINDOWS: u32 = 1 << 0;
pub const BRAIN_FLAG_HAS_MXFP4_INDEX_K: u32 = 1 << 1;
pub const BRAIN_FLAG_HAS_FP16_INDEX_K: u32 = 1 << 2;

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (ZERO external crates)
// ============================================================================

const SHA256_H0: [u32; 8] = [
    0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
    0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    fn compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let o = i * 4;
            w[i] = u32::from_be_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let blk = self.buf;
            Self::compress_block(&mut self.state, &blk);
            self.buf_len = 0;
            data = &data[need..];
        }
        while data.len() >= 64 {
            let blk: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress_block(&mut self.state, blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            Self::compress_block(&mut self.state, &blk);
            self.buf.fill(0);
        } else {
            self.buf[self.buf_len..56].fill(0);
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let blk = self.buf;
        Self::compress_block(&mut self.state, &blk);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn sha256_hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

// ============================================================================
// Brain Name Validation & Default Directory
// ============================================================================

pub use dyalith_config::maya_config::default_brain_dir;


/// Sanitize and validate a logical brain name (rejecting path traversal, slashes, hidden names, or empty input).
pub fn validate_brain_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let stripped = trimmed.strip_suffix(".brain").unwrap_or(trimmed);
    if stripped.is_empty() {
        return Err("brain name must not be empty".to_string());
    }
    if stripped.len() > 128 {
        return Err(format!("brain name too long ({} > 128 chars)", stripped.len()));
    }
    if stripped.contains("..") || stripped.contains('/') || stripped.contains('\\') {
        return Err(format!("invalid brain name '{raw}': path separators or '..' are forbidden"));
    }
    let first = stripped.as_bytes()[0];
    if !first.is_ascii_alphanumeric() {
        return Err(format!("invalid brain name '{raw}': must start with ASCII alphanumeric"));
    }
    if !stripped
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(format!(
            "invalid brain name '{raw}': allowed characters are [A-Za-z0-9._-]"
        ));
    }
    Ok(stripped.to_string())
}

pub fn brain_file_path(brain_dir: &str, name: &str) -> Result<PathBuf, String> {
    let clean = validate_brain_name(name)?;
    Ok(Path::new(brain_dir).join(format!("{clean}.brain")))
}

// ============================================================================
// Model / Format Fingerprint & Header Encoding
// ============================================================================

pub fn kv_format_to_u32(fmt: KvFormat) -> u32 {
    match fmt {
        KvFormat::Fp16 => 0,
        KvFormat::Int8 => 1,
        KvFormat::Fp4 => 2,
        KvFormat::TurboQuant => 3,
    }
}

pub fn kv_format_from_u32(v: u32) -> Result<KvFormat, String> {
    match v {
        0 => Ok(KvFormat::Fp16),
        1 => Ok(KvFormat::Int8),
        2 => Ok(KvFormat::Fp4),
        3 => Ok(KvFormat::TurboQuant),
        other => Err(format!("unknown VTBRN001 kv_format code {other}")),
    }
}

/// Canonical model & KV compatibility fingerprint checked strictly on every `.brain` load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrainFingerprint {
    pub model_fingerprint: [u8; 32],
    pub kv_format: KvFormat,
    pub num_layers: u32,
    pub yarn_factor_bits: u64,
}

impl BrainFingerprint {
    pub fn compute(
        model_id: &str,
        model_kind: &str,
        num_layers: usize,
        kv_format: KvFormat,
        effective_yarn_factor: f64,
    ) -> Self {
        let mut h = Sha256::new();
        h.update(b"VTBRN001-MODEL-FP-V1\0");
        h.update(model_id.as_bytes());
        h.update(b"\0");
        h.update(model_kind.as_bytes());
        h.update(b"\0");
        h.update(&(num_layers as u32).to_le_bytes());
        h.update(&(HEAD_DIM as u32).to_le_bytes());
        h.update(&(INDEX_HEAD_DIM as u32).to_le_bytes());
        h.update(&(WINDOW_SIZE as u32).to_le_bytes());
        for &r in &KV_SOURCE_RATIOS {
            h.update(&(r as u32).to_le_bytes());
        }
        // Round YaRN factor to 1e-4 to avoid spurious floating noise while keeping 16.0 vs 32.0 vs 64.0 vs 160.0 exact.
        let yarn_canon = (effective_yarn_factor * 10_000.0).round() / 10_000.0;
        Self {
            model_fingerprint: h.finalize(),
            kv_format,
            num_layers: num_layers as u32,
            yarn_factor_bits: yarn_canon.to_bits(),
        }
    }

    pub fn for_config(cfg: &MayaConfig) -> Self {
        let kind = if is_maya_iq2_dir(&cfg.model_dir) {
            "maya-iq2"
        } else {
            "mxfp4-safetensors"
        };
        Self::compute(
            "DeepSeek-V4.1-Flash-1214",
            kind,
            cfg.num_layers,
            cfg.kv_format,
            cfg.effective_yarn_factor(),
        )
    }

    pub fn hex(&self) -> String {
        sha256_hex(&self.model_fingerprint)
    }

    pub fn verify_header(&self, hdr: &BrainHeader) -> Result<(), String> {
        if !ct_eq_32(&self.model_fingerprint, &hdr.model_fingerprint) {
            return Err(format!(
                "brain model fingerprint mismatch: file={}.. engine={}..",
                &sha256_hex(&hdr.model_fingerprint)[..16],
                &self.hex()[..16]
            ));
        }
        if hdr.kv_format != self.kv_format {
            return Err(format!(
                "brain kv_format mismatch: file={} engine={}",
                hdr.kv_format.as_str(),
                self.kv_format.as_str()
            ));
        }
        if hdr.num_layers != self.num_layers {
            return Err(format!(
                "brain num_layers mismatch: file={} engine={}",
                hdr.num_layers, self.num_layers
            ));
        }
        if hdr.yarn_factor_bits != self.yarn_factor_bits {
            return Err(format!(
                "brain yarn_factor mismatch: file={:.4} engine={:.4}",
                f64::from_bits(hdr.yarn_factor_bits),
                f64::from_bits(self.yarn_factor_bits)
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrainHeader {
    pub version: u32,
    pub flags: u32,
    pub kv_format: KvFormat,
    pub num_layers: u32,
    pub num_win_layers: u32,
    pub window_len: u32,
    pub pos: u64,
    pub created_unix: u64,
    pub yarn_factor_bits: u64,
    pub model_fingerprint: [u8; 32],
    pub compress_lens: [u64; 4],
    pub meta_json_len: u32,
}

impl BrainHeader {
    pub fn to_bytes(&self) -> [u8; BRAIN_HEADER_BYTES] {
        let mut b = [0u8; BRAIN_HEADER_BYTES];
        b[0..8].copy_from_slice(&BRAIN_MAGIC);
        b[8..12].copy_from_slice(&self.version.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..20].copy_from_slice(&kv_format_to_u32(self.kv_format).to_le_bytes());
        b[20..24].copy_from_slice(&self.num_layers.to_le_bytes());
        b[24..28].copy_from_slice(&self.num_win_layers.to_le_bytes());
        b[28..32].copy_from_slice(&self.window_len.to_le_bytes());
        b[32..40].copy_from_slice(&self.pos.to_le_bytes());
        b[40..48].copy_from_slice(&self.created_unix.to_le_bytes());
        b[48..56].copy_from_slice(&self.yarn_factor_bits.to_le_bytes());
        b[56..88].copy_from_slice(&self.model_fingerprint);
        for s in 0..4 {
            let off = 88 + s * 8;
            b[off..off + 8].copy_from_slice(&self.compress_lens[s].to_le_bytes());
        }
        b[120..124].copy_from_slice(&self.meta_json_len.to_le_bytes());
        // [124..128] reserved = 0
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < BRAIN_HEADER_BYTES {
            return Err(format!(
                "truncated VTBRN001 header ({} < {BRAIN_HEADER_BYTES} bytes)",
                b.len()
            ));
        }
        if b[0..8] != BRAIN_MAGIC {
            return Err("invalid .brain magic (expected VTBRN001)".to_string());
        }
        let version = u32::from_le_bytes(b[8..12].try_into().unwrap());
        if version != BRAIN_VERSION {
            return Err(format!(
                "unsupported VTBRN001 version {version} (expected {BRAIN_VERSION})"
            ));
        }
        let flags = u32::from_le_bytes(b[12..16].try_into().unwrap());
        let kv_format = kv_format_from_u32(u32::from_le_bytes(b[16..20].try_into().unwrap()))?;
        let num_layers = u32::from_le_bytes(b[20..24].try_into().unwrap());
        let num_win_layers = u32::from_le_bytes(b[24..28].try_into().unwrap());
        let window_len = u32::from_le_bytes(b[28..32].try_into().unwrap());
        let pos = u64::from_le_bytes(b[32..40].try_into().unwrap());
        let created_unix = u64::from_le_bytes(b[40..48].try_into().unwrap());
        let yarn_factor_bits = u64::from_le_bytes(b[48..56].try_into().unwrap());
        let mut model_fingerprint = [0u8; 32];
        model_fingerprint.copy_from_slice(&b[56..88]);
        let mut compress_lens = [0u64; 4];
        for s in 0..4 {
            let off = 88 + s * 8;
            compress_lens[s] = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
        }
        let meta_json_len = u32::from_le_bytes(b[120..124].try_into().unwrap());
        let reserved = u32::from_le_bytes(b[124..128].try_into().unwrap());
        if reserved != 0 {
            return Err(format!("non-zero VTBRN001 reserved field: 0x{reserved:08x}"));
        }
        if (window_len as usize) > WINDOW_SIZE {
            return Err(format!("invalid VTBRN001 window_len {window_len} > {WINDOW_SIZE}"));
        }
        if (window_len as u64) != pos.min(WINDOW_SIZE as u64) {
            return Err(format!(
                "inconsistent VTBRN001 window_len {window_len} for pos {pos}"
            ));
        }
        if (num_win_layers as usize) > TOTAL_LAYERS {
            return Err(format!(
                "invalid VTBRN001 num_win_layers {num_win_layers} > {TOTAL_LAYERS}"
            ));
        }
        if meta_json_len > 1024 * 1024 {
            return Err(format!("VTBRN001 meta_json too large ({meta_json_len} B)"));
        }
        Ok(Self {
            version,
            flags,
            kv_format,
            num_layers,
            num_win_layers,
            window_len,
            pos,
            created_unix,
            yarn_factor_bits,
            model_fingerprint,
            compress_lens,
            meta_json_len,
        })
    }
}

/// Canonical TP-independent `index_k` bank payload stored inside `VTBRN001`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BrainIndexKBank {
    Empty,
    /// `[clen, 128]` FP16 (`clen * 256` bytes), used by `Fp16` / `Int8`.
    Fp16(Vec<u8>),
    /// Canonical global-slot order (`cpos = 0..clen`):
    /// `w` = `[clen, 64]` E2M1 bytes, `s` = `[clen, 4]` `ue8m0` scale bytes (`clen * 68` bytes total).
    /// Portable across `TP = 1, 2, 4`!
    Mxfp4 { w: Vec<u8>, s: Vec<u8> },
}

impl Default for BrainIndexKBank {
    fn default() -> Self {
        Self::Empty
    }
}

impl BrainIndexKBank {
    pub fn kind_byte(&self) -> u8 {
        match self {
            Self::Empty => 0,
            Self::Fp16(_) => 1,
            Self::Mxfp4 { .. } => 2,
        }
    }

    pub fn payload_len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Fp16(b) => b.len(),
            Self::Mxfp4 { w, s } => w.len() + s.len(),
        }
    }
}

/// Complete in-memory representation of one `.brain` (`VTBRN001`) KV snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrainContainer {
    pub header: BrainHeader,
    pub meta_json: String,
    pub token_ids: Vec<u32>,
    /// Compact live SWA sliding window in logical order `[pos - window_len .. pos)` for layers `0..num_win_layers`.
    /// Exact byte length: `num_win_layers * window_len * HEAD_DIM * 2`.
    pub window_kv: Vec<u8>,
    /// Ratio-2 compressor partial states `(kv_state, sc_state)` for the 3 ratio-2 sources `[2, 8, 14]`.
    pub comp_states: [(Vec<u8>, Vec<u8>); 3],
    /// Compressed KV banks `[0..4]` encoded in `header.kv_format`:
    /// - `Fp4`: `[clen, 256]` E2M1 followed by `[clen, 32]` E4M3FN (`clen * 288` B)
    /// - `TurboQuant`: `clen` packed `TurboQuant512` (`clen * 260` B)
    /// - `Int8`: `clen * 516` B
    /// - `Fp16`: `clen * 1024` B
    pub compress_kv: [Vec<u8>; 4],
    /// TP-portable canonical-order `index_k` banks `[0..4]`.
    pub index_k: [BrainIndexKBank; 4],
}

/// Streaming writer that updates a running `Sha256` over every written byte.
struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
    written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            written: 0,
        }
    }

    fn write_hashed(&mut self, data: &[u8]) -> Result<(), String> {
        self.hasher.update(data);
        self.inner
            .write_all(data)
            .map_err(|e| format!("write .brain payload: {e}"))?;
        self.written += data.len() as u64;
        Ok(())
    }

    fn finish_with_sha256(mut self) -> Result<(u64, [u8; 32], W), String> {
        let digest = self.hasher.finalize();
        self.inner
            .write_all(&digest)
            .map_err(|e| format!("write .brain SHA-256 trailer: {e}"))?;
        self.inner
            .flush()
            .map_err(|e| format!("flush .brain file: {e}"))?;
        self.written += BRAIN_SHA256_BYTES as u64;
        Ok((self.written, digest, self.inner))
    }
}

/// Streaming reader that hashes every payload byte up to `payload_len` while reading sequentially.
struct HashingReader<R: Read> {
    inner: R,
    hasher: Sha256,
    read_bytes: u64,
    payload_limit: u64,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R, payload_limit: u64) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            read_bytes: 0,
            payload_limit,
        }
    }

    fn read_exact_hashed(&mut self, dst: &mut [u8]) -> Result<(), String> {
        let next = self
            .read_bytes
            .checked_add(dst.len() as u64)
            .ok_or_else(|| "VTBRN001 byte counter overflow".to_string())?;
        if next > self.payload_limit {
            return Err(format!(
                "truncated VTBRN001 payload (requested {} B past end {})",
                next - self.payload_limit,
                self.payload_limit
            ));
        }
        self.inner
            .read_exact(dst)
            .map_err(|e| format!("read VTBRN001 payload: {e}"))?;
        self.hasher.update(dst);
        self.read_bytes = next;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let mut b = [0u8; 1];
        self.read_exact_hashed(&mut b)?;
        Ok(b[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact_hashed(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact_hashed(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn verify_trailer(mut self) -> Result<[u8; 32], String> {
        if self.read_bytes != self.payload_limit {
            return Err(format!(
                "VTBRN001 trailing junk bytes: parsed {} B != payload {} B",
                self.read_bytes, self.payload_limit
            ));
        }
        let mut stored = [0u8; BRAIN_SHA256_BYTES];
        self.inner
            .read_exact(&mut stored)
            .map_err(|e| format!("read VTBRN001 SHA-256 trailer: {e}"))?;
        let computed = self.hasher.finalize();
        if !ct_eq_32(&computed, &stored) {
            return Err(format!(
                "VTBRN001 SHA-256 integrity mismatch: stored={} computed={}",
                sha256_hex(&stored),
                sha256_hex(&computed)
            ));
        }
        Ok(computed)
    }
}

impl BrainContainer {
    /// Approximate heap RAM footprint of this in-memory KV container (bytes).
    pub fn approx_ram_bytes(&self) -> usize {
        let mut n = BRAIN_HEADER_BYTES
            + self.meta_json.len()
            + self.token_ids.len() * 4
            + self.window_kv.len();
        for s in 0..3 {
            n += self.comp_states[s].0.len() + self.comp_states[s].1.len();
        }
        for s in 0..4 {
            n += self.compress_kv[s].len() + self.index_k[s].payload_len();
        }
        n
    }

    pub fn validate_internal(&self) -> Result<(), String> {
        let h = &self.header;
        if (h.pos as usize) != self.token_ids.len() {
            return Err(format!(
                "VTBRN001 pos {} != token_ids.len() {}",
                h.pos,
                self.token_ids.len()
            ));
        }
        let expected_win = (h.num_win_layers as usize)
            .checked_mul(h.window_len as usize)
            .and_then(|v| v.checked_mul(HEAD_DIM * 2))
            .ok_or_else(|| "VTBRN001 window size overflow".to_string())?;
        if self.window_kv.len() != expected_win {
            return Err(format!(
                "VTBRN001 window_kv len {} != expected {expected_win}",
                self.window_kv.len()
            ));
        }
        let kv_stride = h.kv_format.bytes_per_kv_vec();
        for s in 0..4 {
            let clen = h.compress_lens[s] as usize;
            let exp_kv = clen
                .checked_mul(kv_stride)
                .ok_or_else(|| "VTBRN001 compress_kv size overflow".to_string())?;
            if self.compress_kv[s].len() != exp_kv {
                return Err(format!(
                    "VTBRN001 bank {s} compress_kv len {} != expected {exp_kv} (clen={clen}, fmt={})",
                    self.compress_kv[s].len(),
                    h.kv_format.as_str()
                ));
            }
            match &self.index_k[s] {
                BrainIndexKBank::Empty => {
                    if clen != 0 {
                        return Err(format!(
                            "VTBRN001 bank {s} index_k is Empty while compress_len={clen}"
                        ));
                    }
                }
                BrainIndexKBank::Fp16(b) => {
                    let exp = clen * INDEX_HEAD_DIM * 2;
                    if b.len() != exp {
                        return Err(format!(
                            "VTBRN001 bank {s} FP16 index_k len {} != expected {exp}",
                            b.len()
                        ));
                    }
                }
                BrainIndexKBank::Mxfp4 { w, s: sc } => {
                    if w.len() != clen * 64 || sc.len() != clen * 4 {
                        return Err(format!(
                            "VTBRN001 bank {s} MXFP4 index_k lens ({}, {}) != ({}, {})",
                            w.len(),
                            sc.len(),
                            clen * 64,
                            clen * 4
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn write_body_into_hasher<W: Write>(&self, hw: &mut HashingWriter<W>) -> Result<(), String> {
        self.validate_internal()?;
        let mut hdr = self.header.clone();
        hdr.meta_json_len = self.meta_json.len() as u32;

        hw.write_hashed(&hdr.to_bytes())?;
        if !self.meta_json.is_empty() {
            hw.write_hashed(self.meta_json.as_bytes())?;
        }
        for &tid in &self.token_ids {
            hw.write_hashed(&tid.to_le_bytes())?;
        }
        if !self.window_kv.is_empty() {
            hw.write_hashed(&self.window_kv)?;
        }
        for s in 0..3 {
            let (ref kv_st, ref sc_st) = self.comp_states[s];
            hw.write_hashed(&(kv_st.len() as u32).to_le_bytes())?;
            if !kv_st.is_empty() {
                hw.write_hashed(kv_st)?;
            }
            hw.write_hashed(&(sc_st.len() as u32).to_le_bytes())?;
            if !sc_st.is_empty() {
                hw.write_hashed(sc_st)?;
            }
        }
        for s in 0..4 {
            let bank = &self.compress_kv[s];
            hw.write_hashed(&(bank.len() as u64).to_le_bytes())?;
            if !bank.is_empty() {
                hw.write_hashed(bank)?;
            }
        }
        for s in 0..4 {
            let ik = &self.index_k[s];
            hw.write_hashed(&[ik.kind_byte()])?;
            hw.write_hashed(&(ik.payload_len() as u64).to_le_bytes())?;
            match ik {
                BrainIndexKBank::Empty => {}
                BrainIndexKBank::Fp16(b) => {
                    if !b.is_empty() {
                        hw.write_hashed(b)?;
                    }
                }
                BrainIndexKBank::Mxfp4 { w, s: sc } => {
                    if !w.is_empty() {
                        hw.write_hashed(w)?;
                    }
                    if !sc.is_empty() {
                        hw.write_hashed(sc)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn write_to_stream<W: Write>(&self, writer: W) -> Result<(u64, [u8; 32], W), String> {
        let mut hw = HashingWriter::new(writer);
        self.write_body_into_hasher(&mut hw)?;
        hw.finish_with_sha256()
    }

    fn read_body_from_hasher<R: Read>(
        hr: &mut HashingReader<R>,
        expected: Option<&BrainFingerprint>,
    ) -> Result<Self, String> {
        let mut hdr_bytes = [0u8; BRAIN_HEADER_BYTES];
        hr.read_exact_hashed(&mut hdr_bytes)?;
        let header = BrainHeader::from_bytes(&hdr_bytes)?;
        if let Some(fp) = expected {
            fp.verify_header(&header)?;
        }

        let mut meta_buf = vec![0u8; header.meta_json_len as usize];
        if !meta_buf.is_empty() {
            hr.read_exact_hashed(&mut meta_buf)?;
        }
        let meta_json = String::from_utf8(meta_buf)
            .map_err(|e| format!("invalid UTF-8 in VTBRN001 meta_json: {e}"))?;

        let pos = header.pos as usize;
        let tok_bytes_len = pos
            .checked_mul(4)
            .ok_or_else(|| "VTBRN001 token_ids size overflow".to_string())?;
        let mut tok_raw = vec![0u8; tok_bytes_len];
        if !tok_raw.is_empty() {
            hr.read_exact_hashed(&mut tok_raw)?;
        }
        let mut token_ids = Vec::with_capacity(pos);
        for ch in tok_raw.chunks_exact(4) {
            token_ids.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }

        let win_len_bytes = (header.num_win_layers as usize)
            .checked_mul(header.window_len as usize)
            .and_then(|v| v.checked_mul(HEAD_DIM * 2))
            .ok_or_else(|| "VTBRN001 window_kv size overflow".to_string())?;
        let mut window_kv = vec![0u8; win_len_bytes];
        if !window_kv.is_empty() {
            hr.read_exact_hashed(&mut window_kv)?;
        }

        let mut comp_states: [(Vec<u8>, Vec<u8>); 3] = Default::default();
        for s in 0..3 {
            let kv_l = hr.read_u32()? as usize;
            if kv_l != 0 && kv_l != COMP_STATE_BYTES {
                return Err(format!("invalid VTBRN001 comp_state[{s}].kv len {kv_l}"));
            }
            let mut kv_b = vec![0u8; kv_l];
            if kv_l > 0 {
                hr.read_exact_hashed(&mut kv_b)?;
            }
            let sc_l = hr.read_u32()? as usize;
            if sc_l != 0 && sc_l != COMP_STATE_BYTES {
                return Err(format!("invalid VTBRN001 comp_state[{s}].sc len {sc_l}"));
            }
            let mut sc_b = vec![0u8; sc_l];
            if sc_l > 0 {
                hr.read_exact_hashed(&mut sc_b)?;
            }
            comp_states[s] = (kv_b, sc_b);
        }

        let kv_stride = header.kv_format.bytes_per_kv_vec();
        let mut compress_kv: [Vec<u8>; 4] = Default::default();
        for s in 0..4 {
            let blen = hr.read_u64()? as usize;
            let expected_len = (header.compress_lens[s] as usize)
                .checked_mul(kv_stride)
                .ok_or_else(|| "VTBRN001 compress_kv bank overflow".to_string())?;
            if blen != expected_len {
                return Err(format!(
                    "VTBRN001 bank {s} compress_kv len {blen} != expected {expected_len}"
                ));
            }
            let mut buf = vec![0u8; blen];
            if blen > 0 {
                hr.read_exact_hashed(&mut buf)?;
            }
            compress_kv[s] = buf;
        }

        let mut index_k: [BrainIndexKBank; 4] = Default::default();
        for s in 0..4 {
            let kind = hr.read_u8()?;
            let ilen = hr.read_u64()? as usize;
            let clen = header.compress_lens[s] as usize;
            index_k[s] = match kind {
                0 => {
                    if ilen != 0 || clen != 0 {
                        return Err(format!(
                            "VTBRN001 bank {s} empty index_k inconsistent (ilen={ilen}, clen={clen})"
                        ));
                    }
                    BrainIndexKBank::Empty
                }
                1 => {
                    let exp = clen * INDEX_HEAD_DIM * 2;
                    if ilen != exp {
                        return Err(format!(
                            "VTBRN001 bank {s} FP16 index_k len {ilen} != expected {exp}"
                        ));
                    }
                    let mut buf = vec![0u8; ilen];
                    if ilen > 0 {
                        hr.read_exact_hashed(&mut buf)?;
                    }
                    BrainIndexKBank::Fp16(buf)
                }
                2 => {
                    let w_len = clen * 64;
                    let s_len = clen * 4;
                    if ilen != w_len + s_len {
                        return Err(format!(
                            "VTBRN001 bank {s} MXFP4 index_k len {ilen} != expected {}",
                            w_len + s_len
                        ));
                    }
                    let mut w = vec![0u8; w_len];
                    let mut sc = vec![0u8; s_len];
                    if w_len > 0 {
                        hr.read_exact_hashed(&mut w)?;
                    }
                    if s_len > 0 {
                        hr.read_exact_hashed(&mut sc)?;
                    }
                    BrainIndexKBank::Mxfp4 { w, s: sc }
                }
                other => {
                    return Err(format!("unknown VTBRN001 index_k kind {other} on bank {s}"));
                }
            };
        }

        let container = Self {
            header,
            meta_json,
            token_ids,
            window_kv,
            comp_states,
            compress_kv,
            index_k,
        };
        container.validate_internal()?;
        Ok(container)
    }

    fn read_from_stream<R: Read>(
        reader: R,
        total_len: u64,
        expected: Option<&BrainFingerprint>,
    ) -> Result<(Self, [u8; 32]), String> {
        let min_bytes = (BRAIN_HEADER_BYTES + BRAIN_SHA256_BYTES) as u64;
        if total_len < min_bytes {
            return Err(format!(
                "VTBRN001 file too small ({total_len} < {min_bytes} bytes)"
            ));
        }
        let payload_limit = total_len - BRAIN_SHA256_BYTES as u64;
        let mut hr = HashingReader::new(reader, payload_limit);
        let container = Self::read_body_from_hasher(&mut hr, expected)?;
        // Verify SHA-256 over the entire file BEFORE returning the parsed container!
        let digest = hr.verify_trailer()?;
        Ok((container, digest))
    }

    /// Serialize to an in-memory byte vector (including trailing 32-byte SHA-256).
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let (_, _, buf) = self.write_to_stream(&mut out)?;
        let _ = buf;
        Ok(out)
    }

    /// Parse and strictly verify an in-memory `VTBRN001` buffer (SHA-256 + optional fingerprint).
    pub fn from_bytes_verified(
        bytes: &[u8],
        expected: Option<&BrainFingerprint>,
    ) -> Result<(Self, [u8; 32]), String> {
        // First verify whole-buffer SHA-256 immediately so even header-level corruption fails on SHA-256!
        let min_bytes = BRAIN_HEADER_BYTES + BRAIN_SHA256_BYTES;
        if bytes.len() < min_bytes {
            return Err(format!(
                "VTBRN001 buffer too small ({} < {min_bytes} bytes)",
                bytes.len()
            ));
        }
        let payload_len = bytes.len() - BRAIN_SHA256_BYTES;
        let stored: [u8; 32] = bytes[payload_len..].try_into().unwrap();
        let computed = sha256_bytes(&bytes[..payload_len]);
        if !ct_eq_32(&computed, &stored) {
            return Err(format!(
                "VTBRN001 SHA-256 integrity mismatch: stored={} computed={}",
                sha256_hex(&stored),
                sha256_hex(&computed)
            ));
        }
        Self::read_from_stream(std::io::Cursor::new(bytes), bytes.len() as u64, expected)
    }

    /// Stream-write `.brain` atomically (`tmp -> sync_all -> rename`) so readers never see partial files.
    pub fn save_atomic(&self, path: &Path) -> Result<(u64, [u8; 32]), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create brain_dir {}: {e}", parent.display()))?;
            }
        }
        let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".{}.tmp.{}.{}",
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("brain"),
            std::process::id(),
            seq
        );
        let tmp_path = path.with_file_name(tmp_name);
        let file = File::create(&tmp_path)
            .map_err(|e| format!("create temp brain {}: {e}", tmp_path.display()))?;
        let bw = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let res = self.write_to_stream(bw);
        match res {
            Ok((bytes_written, digest, bw_done)) => {
                let inner_file = bw_done
                    .into_inner()
                    .map_err(|e| format!("flush temp brain {}: {e}", tmp_path.display()))?;
                inner_file
                    .sync_all()
                    .map_err(|e| format!("sync temp brain {}: {e}", tmp_path.display()))?;
                drop(inner_file);
                fs::rename(&tmp_path, path)
                    .map_err(|e| format!("atomic rename {} -> {}: {e}", tmp_path.display(), path.display()))?;
                Ok((bytes_written, digest))
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                Err(e)
            }
        }
    }

    /// Load and strictly verify a `.brain` file from disk (full SHA-256 + model/format/YaRN fingerprint).
    pub fn load_from_file_verified(
        path: &Path,
        expected: Option<&BrainFingerprint>,
    ) -> Result<(Self, [u8; 32]), String> {
        let meta = fs::metadata(path)
            .map_err(|e| format!("open .brain {}: {e}", path.display()))?;
        let total_len = meta.len();
        let min_bytes = (BRAIN_HEADER_BYTES + BRAIN_SHA256_BYTES) as u64;
        if total_len < min_bytes {
            return Err(format!(
                "VTBRN001 file {} too small ({total_len} < {min_bytes} bytes)",
                path.display()
            ));
        }

        // Pass 1: verify SHA-256 across the ENTIRE file BEFORE trusting any header/length fields!
        {
            let mut f = File::open(path)
                .map_err(|e| format!("open .brain {}: {e}", path.display()))?;
            let payload_len = total_len - BRAIN_SHA256_BYTES as u64;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 1024 * 1024];
            let mut rem = payload_len;
            while rem > 0 {
                let take = (rem as usize).min(buf.len());
                f.read_exact(&mut buf[..take])
                    .map_err(|e| format!("hash read {}: {e}", path.display()))?;
                hasher.update(&buf[..take]);
                rem -= take as u64;
            }
            let mut stored = [0u8; BRAIN_SHA256_BYTES];
            f.read_exact(&mut stored)
                .map_err(|e| format!("read SHA-256 trailer {}: {e}", path.display()))?;
            let computed = hasher.finalize();
            if !ct_eq_32(&computed, &stored) {
                return Err(format!(
                    "VTBRN001 SHA-256 integrity mismatch in {}: stored={} computed={}",
                    path.display(),
                    sha256_hex(&stored),
                    sha256_hex(&computed)
                ));
            }
        }

        // Pass 2: parse verified payload (OS page cache hot from Pass 1) and enforce fingerprint!
        let f = File::open(path)
            .map_err(|e| format!("reopen .brain {}: {e}", path.display()))?;
        let br = BufReader::with_capacity(4 * 1024 * 1024, f);
        Self::read_from_stream(br, total_len, expected)
    }
}

// ============================================================================
// Fast Header Inspection & Directory Listing (`GET /v1/brains`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct BrainFileSummary {
    pub name: String,
    pub file: String,
    pub bytes: u64,
    pub pos: u64,
    pub kv_format: KvFormat,
    pub num_layers: u32,
    pub yarn_factor: f64,
    pub created_unix: u64,
    pub compatible: bool,
    pub incompatibility_reason: Option<String>,
    pub fingerprint_hex: String,
    pub sha256_hex: String,
    pub meta_json: String,
    pub loaded_slot: Option<usize>,
}

impl BrainFileSummary {
    pub fn to_json(&self) -> String {
        let slot_s = match self.loaded_slot {
            Some(s) => s.to_string(),
            None => "null".to_string(),
        };
        let reason_s = match &self.incompatibility_reason {
            Some(r) => json_quote(r),
            None => "null".to_string(),
        };
        format!(
            concat!(
                "{{\"name\":{},\"file\":{},\"bytes\":{},\"pos\":{},\"kv_format\":{},",
                "\"num_layers\":{},\"yarn_factor\":{:.4},\"created_unix\":{},",
                "\"compatible\":{},\"incompatibility_reason\":{},",
                "\"fingerprint\":{},\"sha256\":{},\"loaded_slot\":{}}}"
            ),
            json_quote(&self.name),
            json_quote(&self.file),
            self.bytes,
            self.pos,
            json_quote(self.kv_format.as_str()),
            self.num_layers,
            self.yarn_factor,
            self.created_unix,
            self.compatible,
            reason_s,
            json_quote(&self.fingerprint_hex),
            json_quote(&self.sha256_hex),
            slot_s,
        )
    }
}

/// Fast metadata read for `GET /v1/brains` (reads only 128B header + optional meta_json + trailing 32B digest).
pub fn inspect_brain_file(
    path: &Path,
    expected: Option<&BrainFingerprint>,
) -> Result<BrainFileSummary, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    let bytes = f
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    if bytes < (BRAIN_HEADER_BYTES + BRAIN_SHA256_BYTES) as u64 {
        return Err(format!("truncated .brain file ({bytes} B)"));
    }
    let mut hdr_b = [0u8; BRAIN_HEADER_BYTES];
    f.read_exact(&mut hdr_b)
        .map_err(|e| format!("read header {}: {e}", path.display()))?;
    let hdr = BrainHeader::from_bytes(&hdr_b)?;
    let mut meta_buf = vec![0u8; hdr.meta_json_len as usize];
    if !meta_buf.is_empty() {
        f.read_exact(&mut meta_buf)
            .map_err(|e| format!("read meta_json {}: {e}", path.display()))?;
    }
    let meta_json = String::from_utf8_lossy(&meta_buf).into_owned();
    f.seek(SeekFrom::End(-(BRAIN_SHA256_BYTES as i64)))
        .map_err(|e| format!("seek trailer {}: {e}", path.display()))?;
    let mut digest = [0u8; BRAIN_SHA256_BYTES];
    f.read_exact(&mut digest)
        .map_err(|e| format!("read trailer {}: {e}", path.display()))?;

    let file = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown.brain")
        .to_string();
    let name = file.strip_suffix(".brain").unwrap_or(&file).to_string();
    let (compatible, incompatibility_reason) = match expected {
        Some(fp) => match fp.verify_header(&hdr) {
            Ok(()) => (true, None),
            Err(r) => (false, Some(r)),
        },
        None => (true, None),
    };
    Ok(BrainFileSummary {
        name,
        file,
        bytes,
        pos: hdr.pos,
        kv_format: hdr.kv_format,
        num_layers: hdr.num_layers,
        yarn_factor: f64::from_bits(hdr.yarn_factor_bits),
        created_unix: hdr.created_unix,
        compatible,
        incompatibility_reason,
        fingerprint_hex: sha256_hex(&hdr.model_fingerprint),
        sha256_hex: sha256_hex(&digest),
        meta_json,
        loaded_slot: None,
    })
}

/// List all valid `*.brain` containers in `brain_dir`, sorted alphabetically by name.
pub fn list_brains_in_dir(
    brain_dir: &str,
    expected: Option<&BrainFingerprint>,
    slot_brains: &[Option<String>],
) -> Vec<BrainFileSummary> {
    let Ok(rd) = fs::read_dir(brain_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("brain") {
            continue;
        }
        if let Ok(mut summary) = inspect_brain_file(&path, expected) {
            summary.loaded_slot = slot_brains
                .iter()
                .position(|sb| sb.as_deref() == Some(summary.name.as_str()));
            out.push(summary);
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ============================================================================
// TP-Portable Sharded MXFP4 `index_k` Gather / Scatter + Ring Window Helpers
// ============================================================================

/// Interleave per-rank modulo-sharded MXFP4 `index_k` (`cpos % tp == rank`) into canonical global order `0..clen`.
pub fn gather_sharded_mxfp4_ik(
    clen: usize,
    rank_w: &[Vec<u8>],
    rank_s: &[Vec<u8>],
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let tp = rank_w.len();
    if tp == 0 || rank_s.len() != tp {
        return Err("gather_sharded_mxfp4_ik: invalid tp rank slices".to_string());
    }
    let mut out_w = vec![0u8; clen * 64];
    let mut out_s = vec![0u8; clen * 4];
    for cpos in 0..clen {
        let r = cpos % tp;
        let loc = cpos / tp;
        if (loc + 1) * 64 > rank_w[r].len() || (loc + 1) * 4 > rank_s[r].len() {
            return Err(format!(
                "gather_sharded_mxfp4_ik: rank {r} short slice at loc={loc} (cpos={cpos}, clen={clen})"
            ));
        }
        out_w[cpos * 64..(cpos + 1) * 64].copy_from_slice(&rank_w[r][loc * 64..(loc + 1) * 64]);
        out_s[cpos * 4..(cpos + 1) * 4].copy_from_slice(&rank_s[r][loc * 4..(loc + 1) * 4]);
    }
    Ok((out_w, out_s))
}

/// Extract rank `rank`'s modulo-sharded slice (`cpos % tp == rank`) from canonical global-order MXFP4 `index_k`.
pub fn scatter_sharded_mxfp4_ik(
    clen: usize,
    global_w: &[u8],
    global_s: &[u8],
    tp: usize,
    rank: usize,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    if tp == 0 || rank >= tp {
        return Err(format!("scatter_sharded_mxfp4_ik: invalid tp={tp} rank={rank}"));
    }
    if global_w.len() < clen * 64 || global_s.len() < clen * 4 {
        return Err("scatter_sharded_mxfp4_ik: short global buffers".to_string());
    }
    let loc_len = if clen > rank {
        (clen - 1 - rank) / tp + 1
    } else {
        0
    };
    let mut loc_w = vec![0u8; loc_len * 64];
    let mut loc_s = vec![0u8; loc_len * 4];
    for loc in 0..loc_len {
        let cpos = loc * tp + rank;
        loc_w[loc * 64..(loc + 1) * 64].copy_from_slice(&global_w[cpos * 64..(cpos + 1) * 64]);
        loc_s[loc * 4..(loc + 1) * 4].copy_from_slice(&global_s[cpos * 4..(cpos + 1) * 4]);
    }
    Ok((loc_w, loc_s))
}

/// Compute up to 2 contiguous ring-buffer ranges `(ring_slot_start, count)` covering logical positions `[pos - win_len .. pos)`.
pub fn live_window_ring_runs(pos: usize) -> [(usize, usize); 2] {
    let win_len = pos.min(WINDOW_SIZE);
    if win_len == 0 {
        return [(0, 0), (0, 0)];
    }
    let first = pos - win_len;
    let start_slot = first % WINDOW_RING_CAP;
    let first_run = win_len.min(WINDOW_RING_CAP - start_slot);
    let second_run = win_len - first_run;
    [(start_slot, first_run), (0, second_run)]
}

// ============================================================================
// PR #29 Pillar 1: Bounded In-RAM LRU KV Shadow Cache (Spill-on-Evict)
// ============================================================================

/// Default minimum KV token length eligible for automatic RAM spill-on-evict (`16K` tokens).
pub const SHADOW_MIN_TOKENS_DEFAULT: usize = 16_384;
/// PR #30 Pillar 2 (`OBS-11`) + PR #44 (`OBS-32`): Default minimum leading system+tools prefix token
/// length eligible for automatic read-only cross-request prefix caching (`128` tokens).
pub const SYS_PREFIX_MIN_TOKENS_DEFAULT: usize = 128;

/// Maximum intermediate [`ShadowAnchor`] snapshots preserved inside a spilled [`ShadowCheckpoint`]
/// (`8 × 5.5 MiB = 44 MiB` max) so evicted giant sessions still support `OBS-16` partial-LCP compaction reuse!
pub const MAX_SHADOW_ANCHORS: usize = 8;

/// Compact (`<= 5.5 MiB` full 43L or `<= 2.5 MiB` OBS-20 20L encoder-only) bit-exact intermediate
/// sliding-window + compressor-state anchor stored alongside a spilled [`BrainContainer`] in [`KvShadowCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowAnchor {
    pub pos: usize,
    pub valid_layers: u8,
    pub window_kv: Vec<u8>,
    pub comp_states: [(Vec<u8>, Vec<u8>); 3],
}

impl ShadowAnchor {
    #[inline]
    pub fn is_full(&self) -> bool {
        self.valid_layers as usize >= TOTAL_LAYERS
    }

    pub fn approx_ram_bytes(&self) -> usize {
        let mut n = self.window_kv.len();
        for s in 0..3 {
            n += self.comp_states[s].0.len() + self.comp_states[s].1.len();
        }
        n
    }
}

/// Compact (`<= 5.5 MiB`) prefill checkpoint + optional intermediate [`ShadowAnchor`]s preserved
/// alongside a spilled [`BrainContainer`] so multi-turn agent loops that strip `<think>` blocks OR
/// compact/branch mid-conversation still restore in `~50–150 ms` with `0` cold re-prefill!
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowCheckpoint {
    pub ckpt_pos: usize,
    pub ckpt_token_ids: Vec<u32>,
    /// Compact live SWA window `[ckpt_pos - min(ckpt_pos, WINDOW_SIZE) .. ckpt_pos)` for `0..TOTAL_LAYERS`.
    pub ckpt_window_kv: Vec<u8>,
    pub ckpt_comp_states: [(Vec<u8>, Vec<u8>); 3],
    /// PR #31 (`OBS-16`): optional evenly-spaced bit-exact intermediate window anchors (`<= 8`).
    pub anchors: Vec<ShadowAnchor>,
}

impl ShadowCheckpoint {
    pub fn approx_ram_bytes(&self) -> usize {
        let mut n = self.ckpt_token_ids.len() * 4 + self.ckpt_window_kv.len();
        for s in 0..3 {
            n += self.ckpt_comp_states[s].0.len() + self.ckpt_comp_states[s].1.len();
        }
        for a in &self.anchors {
            n += a.approx_ram_bytes();
        }
        n
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShadowCacheStats {
    pub entries: usize,
    pub bytes: usize,
    pub max_bytes: usize,
    pub spills: u64,
    pub hits: u64,
    pub evictions: u64,
}

#[derive(Debug, Clone)]
struct ShadowEntry {
    tenant_id: u64,
    key_hash: [u8; 32],
    container: Arc<BrainContainer>,
    ckpt: Option<ShadowCheckpoint>,
    approx_bytes: usize,
    last_used_tick: u64,
    prompt_len: usize,
}

/// Bounded in-RAM LRU shadow cache storing evicted long (`>= 16K`-token) KV sessions as compact
/// `VTBRN001` [`BrainContainer`] snapshots (plus optional `5.5 MiB` stripped-`<think>` prefill checkpoint).
///
/// Guarantees:
/// - Strictly bounded by `max_bytes` (`--kv-shadow-ram-gib`); evicts least-recently-used entries on pressure.
/// - Strictly checks [`BrainFingerprint`] AND exact token-ID prefix equality before any restore.
/// - Deduplicates / supersedes shorter prefixes of the same growing conversation so repeated spills
///   never bloat RAM with stale earlier turns.
#[derive(Debug)]
pub struct KvShadowCache {
    max_bytes: usize,
    min_tokens: usize,
    supersede_prefixes: bool,
    cur_bytes: usize,
    tick: u64,
    spills: u64,
    hits: u64,
    evictions: u64,
    entries: Vec<ShadowEntry>,
}

impl KvShadowCache {
    pub fn new(max_bytes: usize, min_tokens: usize) -> Self {
        Self {
            max_bytes,
            min_tokens,
            supersede_prefixes: true,
            cur_bytes: 0,
            tick: 0,
            spills: 0,
            hits: 0,
            evictions: 0,
            entries: Vec::new(),
        }
    }

    /// Bounded LRU cache for read-only shared `SystemPrefixCache` entries (`supersede_prefixes = false`
    /// so a longer `system + tools` header NEVER evicts a shorter `system`-only header still used by other subagents!).
    pub fn new_exact_prefix(max_bytes: usize, min_tokens: usize) -> Self {
        Self {
            max_bytes,
            min_tokens,
            supersede_prefixes: false,
            cur_bytes: 0,
            tick: 0,
            spills: 0,
            hits: 0,
            evictions: 0,
            entries: Vec::new(),
        }
    }

    /// Check without mutating LRU state whether an exact `token_ids` sequence with compatible
    /// [`BrainFingerprint`] is already present in this cache (`tenant_id = 0` shared scope).
    pub fn has_exact_prefix(&self, token_ids: &[u32], expected_fp: &BrainFingerprint) -> bool {
        self.has_exact_prefix_for_tenant(0, token_ids, expected_fp)
    }

    /// PR #47: Tenant-isolated exact prefix presence check (`e.tenant_id == tenant_id`).
    pub fn has_exact_prefix_for_tenant(
        &self,
        tenant_id: u64,
        token_ids: &[u32],
        expected_fp: &BrainFingerprint,
    ) -> bool {
        if self.entries.is_empty() || token_ids.is_empty() {
            return false;
        }
        self.entries.iter().any(|e| {
            e.tenant_id == tenant_id
                && e.container.token_ids.len() == token_ids.len()
                && expected_fp.verify_header(&e.container.header).is_ok()
                && e.container.token_ids.as_slice() == token_ids
        })
    }

    pub fn min_tokens(&self) -> usize {
        self.min_tokens
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn is_enabled(&self) -> bool {
        self.max_bytes > 0
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.cur_bytes = 0;
    }

    pub fn stats(&self) -> ShadowCacheStats {
        ShadowCacheStats {
            entries: self.entries.len(),
            bytes: self.cur_bytes,
            max_bytes: self.max_bytes,
            spills: self.spills,
            hits: self.hits,
            evictions: self.evictions,
        }
    }

    fn compute_key_hash(tenant_id: u64, hdr: &BrainHeader, token_ids: &[u32]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"VTBRN001-SHADOW-KEY-V2\0");
        h.update(&tenant_id.to_le_bytes());
        h.update(&hdr.model_fingerprint);
        h.update(&kv_format_to_u32(hdr.kv_format).to_le_bytes());
        h.update(&hdr.num_layers.to_le_bytes());
        h.update(&hdr.yarn_factor_bits.to_le_bytes());
        h.update(&(token_ids.len() as u64).to_le_bytes());
        for &tid in token_ids {
            h.update(&tid.to_le_bytes());
        }
        h.finalize()
    }

    /// Spill a long evicted slot's exact KV snapshot into the bounded in-RAM LRU shadow store (`tenant_id = 0`).
    /// Returns `true` if cached, `false` if disabled, below `min_tokens`, or larger than `max_bytes`.
    pub fn spill(
        &mut self,
        container: Arc<BrainContainer>,
        prompt_len: usize,
        ckpt: Option<ShadowCheckpoint>,
    ) -> bool {
        self.spill_for_tenant(0, container, prompt_len, ckpt)
    }

    /// PR #47: Tenant-isolated KV shadow spill (`tenant_id` strictly partitions dedup, supersede, and lookup).
    pub fn spill_for_tenant(
        &mut self,
        tenant_id: u64,
        container: Arc<BrainContainer>,
        prompt_len: usize,
        ckpt: Option<ShadowCheckpoint>,
    ) -> bool {
        if self.max_bytes == 0 || container.token_ids.len() < self.min_tokens {
            return false;
        }
        let approx_bytes = container.approx_ram_bytes()
            + ckpt.as_ref().map(|c| c.approx_ram_bytes()).unwrap_or(0);
        if approx_bytes == 0 || approx_bytes > self.max_bytes {
            return false;
        }
        let key_hash = Self::compute_key_hash(tenant_id, &container.header, &container.token_ids);
        let new_toks = &container.token_ids;

        // Deduplicate exact key OR replace superseded shorter prefix of the same tenant's conversation!
        let mut i = 0usize;
        while i < self.entries.len() {
            let e = &self.entries[i];
            let same_tenant = e.tenant_id == tenant_id;
            let same_key = same_tenant && ct_eq_32(&e.key_hash, &key_hash);
            let same_fp = same_tenant
                && ct_eq_32(&e.container.header.model_fingerprint, &container.header.model_fingerprint)
                && e.container.header.kv_format == container.header.kv_format
                && e.container.header.yarn_factor_bits == container.header.yarn_factor_bits;
            let old_toks = &e.container.token_ids;
            let supersedes_full = self.supersede_prefixes
                && same_fp
                && !old_toks.is_empty()
                && old_toks.len() <= new_toks.len()
                && new_toks[..old_toks.len()] == old_toks[..];
            let supersedes_ckpt = self.supersede_prefixes
                && same_fp
                && e.ckpt.as_ref().map(|ck| {
                    ck.ckpt_pos > 0
                        && ck.ckpt_pos <= new_toks.len()
                        && ck.ckpt_token_ids.len() == ck.ckpt_pos
                        && new_toks[..ck.ckpt_pos] == ck.ckpt_token_ids[..]
                }).unwrap_or(false);
            if same_key || supersedes_full || supersedes_ckpt {
                let removed = self.entries.swap_remove(i);
                self.cur_bytes = self.cur_bytes.saturating_sub(removed.approx_bytes);
            } else {
                i += 1;
            }
        }

        // Evict least-recently-used entries until `approx_bytes` fits strictly within `max_bytes`.
        while self.cur_bytes + approx_bytes > self.max_bytes && !self.entries.is_empty() {
            let victim_idx = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|&(_, e)| e.last_used_tick)
                .map(|(idx, _)| idx)
                .unwrap();
            let victim = self.entries.swap_remove(victim_idx);
            self.cur_bytes = self.cur_bytes.saturating_sub(victim.approx_bytes);
            self.evictions += 1;
        }
        if self.cur_bytes + approx_bytes > self.max_bytes {
            return false;
        }

        self.tick += 1;
        self.cur_bytes += approx_bytes;
        self.spills += 1;
        self.entries.push(ShadowEntry {
            tenant_id,
            key_hash,
            container,
            ckpt,
            approx_bytes,
            last_used_tick: self.tick,
            prompt_len,
        });
        true
    }

    /// Look up the best compatible cached KV snapshot whose exact token-ID prefix (either full
    /// sequence or stripped-`<think>` checkpoint) is strictly contained in `prompt_ids` (`tenant_id = 0`).
    pub fn lookup_best_prefix(
        &mut self,
        prompt_ids: &[u32],
        expected_fp: &BrainFingerprint,
    ) -> Option<(Arc<BrainContainer>, Option<ShadowCheckpoint>, usize)> {
        self.lookup_best_prefix_for_tenant(0, prompt_ids, expected_fp)
    }

    /// PR #47: Tenant-isolated exact prefix lookup (strictly matches `e.tenant_id == tenant_id`).
    pub fn lookup_best_prefix_for_tenant(
        &mut self,
        tenant_id: u64,
        prompt_ids: &[u32],
        expected_fp: &BrainFingerprint,
    ) -> Option<(Arc<BrainContainer>, Option<ShadowCheckpoint>, usize)> {
        if self.entries.is_empty() || prompt_ids.len() < 2 {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_matched = 0usize;
        let mut best_tick = 0u64;

        for (idx, e) in self.entries.iter().enumerate() {
            if e.tenant_id != tenant_id || expected_fp.verify_header(&e.container.header).is_err() {
                continue;
            }
            let mut matched = 0usize;
            let full_n = e.container.token_ids.len();
            if full_n > 0 && full_n < prompt_ids.len() && prompt_ids[..full_n] == e.container.token_ids[..] {
                matched = full_n;
            } else if let Some(ref ck) = e.ckpt {
                if ck.ckpt_pos > 0
                    && ck.ckpt_pos < prompt_ids.len()
                    && ck.ckpt_token_ids.len() == ck.ckpt_pos
                    && prompt_ids[..ck.ckpt_pos] == ck.ckpt_token_ids[..]
                {
                    matched = ck.ckpt_pos;
                }
            }
            if matched > 0
                && (matched > best_matched || (matched == best_matched && e.last_used_tick > best_tick))
            {
                best_idx = Some(idx);
                best_matched = matched;
                best_tick = e.last_used_tick;
            }
        }

        let idx = best_idx?;
        self.tick += 1;
        self.hits += 1;
        self.entries[idx].last_used_tick = self.tick;
        let e = &self.entries[idx];
        Some((Arc::clone(&e.container), e.ckpt.clone(), best_matched))
    }

    /// PR #31 (`OBS-16`): Look up the best compatible cached KV snapshot that can be restored and
    /// bit-exactly rewound to an exact prefix length `reusable >= min_lcp` (`tenant_id = 0`).
    pub fn lookup_best_partial_prefix(
        &mut self,
        prompt_ids: &[u32],
        expected_fp: &BrainFingerprint,
        min_lcp: usize,
    ) -> Option<(Arc<BrainContainer>, Option<ShadowCheckpoint>, usize)> {
        self.lookup_best_partial_prefix_for_tenant(0, prompt_ids, expected_fp, min_lcp)
    }

    /// PR #47: Tenant-isolated partial-LCP lookup (strictly matches `e.tenant_id == tenant_id`).
    pub fn lookup_best_partial_prefix_for_tenant(
        &mut self,
        tenant_id: u64,
        prompt_ids: &[u32],
        expected_fp: &BrainFingerprint,
        min_lcp: usize,
    ) -> Option<(Arc<BrainContainer>, Option<ShadowCheckpoint>, usize)> {
        if self.entries.is_empty() || prompt_ids.len() < 2 || min_lcp == 0 {
            return None;
        }
        let max_allowed = prompt_ids.len() - 1;
        let mut best_idx: Option<usize> = None;
        let mut best_matched = 0usize;
        let mut best_tick = 0u64;

        for (idx, e) in self.entries.iter().enumerate() {
            if e.tenant_id != tenant_id || expected_fp.verify_header(&e.container.header).is_err() {
                continue;
            }
            let lcp = prompt_ids
                .iter()
                .zip(e.container.token_ids.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(max_allowed);
            let mut matched = 0usize;
            let full_n = e.container.token_ids.len();
            if full_n > 0 && full_n <= lcp {
                matched = full_n;
            }
            if let Some(ref ck) = e.ckpt {
                if ck.ckpt_pos > matched
                    && ck.ckpt_pos <= max_allowed
                    && ck.ckpt_token_ids.len() == ck.ckpt_pos
                    && prompt_ids[..ck.ckpt_pos] == ck.ckpt_token_ids[..]
                {
                    matched = ck.ckpt_pos;
                }
                for a in &ck.anchors {
                    let ced_ok = a.is_full() || prompt_ids.len().saturating_sub(a.pos) >= 2_668;
                    if ced_ok && a.pos > matched && a.pos <= lcp {
                        matched = a.pos;
                    }
                }
            }
            if matched >= min_lcp
                && (matched > best_matched || (matched == best_matched && e.last_used_tick > best_tick))
            {
                best_idx = Some(idx);
                best_matched = matched;
                best_tick = e.last_used_tick;
            }
        }

        let idx = best_idx?;
        self.tick += 1;
        self.hits += 1;
        self.entries[idx].last_used_tick = self.tick;
        let e = &self.entries[idx];
        Some((Arc::clone(&e.container), e.ckpt.clone(), best_matched))
    }

    /// PR #35 Pillar 2 (`VTKV0001`): Export cached entries (most-recently-used first) within `max_bytes`
    /// for graceful-restart persistence in `/dev/shm`.
    pub fn export_entries(&self, max_bytes: usize) -> Vec<KvStateCacheSnapshot> {
        if max_bytes == 0 || self.entries.is_empty() {
            return Vec::new();
        }
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_by(|&a, &b| self.entries[b].last_used_tick.cmp(&self.entries[a].last_used_tick));
        let mut used = 0usize;
        let mut out = Vec::new();
        for idx in order {
            let e = &self.entries[idx];
            if used + e.approx_bytes > max_bytes {
                continue;
            }
            used += e.approx_bytes;
            out.push(KvStateCacheSnapshot {
                prompt_len: e.prompt_len,
                container: Arc::clone(&e.container),
                ckpt: e.ckpt.clone(),
            });
        }
        out
    }
}

// ============================================================================
// PR #35 Pillar 2: Graceful-Restart Hot KV Auto-Persist (`"VTKV0001"` in /dev/shm)
// ============================================================================

pub const STATE_MAGIC: [u8; 8] = *b"VTKV0001";
pub const STATE_VERSION: u32 = 1;
pub const STATE_HEADER_BYTES: usize = 128;
pub const STATE_DEFAULT_DIR: &str = "/dev/shm/volta-tc-nocuda-state";
pub const STATE_FILE_NAME: &str = "volta_kv_state.vtkv";
pub const STATE_DEFAULT_MAX_SHADOW_MIB: usize = 8192;

pub const STATE_FLAG_HAS_SYS_PREFIX: u32 = 1 << 0;
pub const STATE_FLAG_HAS_SHADOW_CACHE: u32 = 1 << 1;

/// Opt-out check for graceful-restart KV state auto-persist (`VOLTA_STATE_PERSIST=0` disables; default ON!).
pub fn resolve_state_persist_enabled() -> bool {
    match std::env::var("VOLTA_STATE_PERSIST") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    }
}

/// Directory for `"VTKV0001"` snapshots (`VOLTA_STATE_DIR`, default `/dev/shm/volta-tc-nocuda-state`).
pub fn resolve_state_dir() -> PathBuf {
    match std::env::var("VOLTA_STATE_DIR") {
        Ok(v) if !v.trim().is_empty() => PathBuf::from(v.trim()),
        _ => PathBuf::from(STATE_DEFAULT_DIR),
    }
}

/// Maximum `KvShadowCache` bytes persisted into `"VTKV0001"` (`VOLTA_STATE_MAX_SHADOW_MIB`, default `8192` MiB).
pub fn resolve_state_max_shadow_bytes() -> usize {
    let mib = std::env::var("VOLTA_STATE_MAX_SHADOW_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(STATE_DEFAULT_MAX_SHADOW_MIB);
    mib.saturating_mul(1024 * 1024)
}

pub fn state_file_path(dir: &Path) -> PathBuf {
    dir.join(STATE_FILE_NAME)
}

/// Strict compatibility fingerprint for `"VTKV0001"` snapshots (model + KV format + kv_mode +
/// num_layers + max_context + YaRN + TP/layout invariants).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvStateFingerprint {
    pub brain_fp: BrainFingerprint,
    pub max_context: u64,
    pub state_fingerprint: [u8; 32],
}

impl KvStateFingerprint {
    pub fn compute(
        brain_fp: BrainFingerprint,
        kv_mode: &str,
        max_context: usize,
        tp_size: usize,
    ) -> Self {
        let mut h = Sha256::new();
        h.update(b"VTKV0001-STATE-FP-V1\0");
        h.update(&brain_fp.model_fingerprint);
        h.update(&kv_format_to_u32(brain_fp.kv_format).to_le_bytes());
        h.update(kv_mode.as_bytes());
        h.update(b"\0");
        h.update(&brain_fp.num_layers.to_le_bytes());
        h.update(&(max_context as u64).to_le_bytes());
        h.update(&brain_fp.yarn_factor_bits.to_le_bytes());
        h.update(&(tp_size as u32).to_le_bytes());
        h.update(&(HEAD_DIM as u32).to_le_bytes());
        h.update(&(WINDOW_SIZE as u32).to_le_bytes());
        for &r in &KV_SOURCE_RATIOS {
            h.update(&(r as u32).to_le_bytes());
        }
        Self {
            brain_fp,
            max_context: max_context as u64,
            state_fingerprint: h.finalize(),
        }
    }

    pub fn for_config(cfg: &MayaConfig) -> Self {
        Self::compute(
            BrainFingerprint::for_config(cfg),
            cfg.kv_mode.as_str(),
            cfg.max_context,
            cfg.gpus.len().max(1),
        )
    }

    pub fn verify_header(&self, hdr: &KvStateHeader) -> Result<(), String> {
        if !ct_eq_32(&self.state_fingerprint, &hdr.state_fingerprint) {
            return Err(format!(
                "VTKV0001 state fingerprint mismatch: file={}.. engine={}..",
                &sha256_hex(&hdr.state_fingerprint)[..16],
                &sha256_hex(&self.state_fingerprint)[..16]
            ));
        }
        if hdr.kv_format != self.brain_fp.kv_format {
            return Err(format!(
                "VTKV0001 kv_format mismatch: file={} engine={}",
                hdr.kv_format.as_str(),
                self.brain_fp.kv_format.as_str()
            ));
        }
        if hdr.num_layers != self.brain_fp.num_layers {
            return Err(format!(
                "VTKV0001 num_layers mismatch: file={} engine={}",
                hdr.num_layers, self.brain_fp.num_layers
            ));
        }
        if hdr.max_context != self.max_context {
            return Err(format!(
                "VTKV0001 max_context mismatch: file={} engine={}",
                hdr.max_context, self.max_context
            ));
        }
        if hdr.yarn_factor_bits != self.brain_fp.yarn_factor_bits {
            return Err(format!(
                "VTKV0001 yarn_factor mismatch: file={:.4} engine={:.4}",
                f64::from_bits(hdr.yarn_factor_bits),
                f64::from_bits(self.brain_fp.yarn_factor_bits)
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvStateHeader {
    pub version: u32,
    pub flags: u32,
    pub kv_format: KvFormat,
    pub num_layers: u32,
    pub parallel_slots: u32,
    pub tp_size: u32,
    pub max_context: u64,
    pub yarn_factor_bits: u64,
    pub created_unix: u64,
    pub state_fingerprint: [u8; 32],
    pub num_hot_slots: u32,
    pub num_sys_prefix_entries: u32,
    pub num_shadow_entries: u32,
}

impl KvStateHeader {
    pub fn to_bytes(&self) -> [u8; STATE_HEADER_BYTES] {
        let mut b = [0u8; STATE_HEADER_BYTES];
        b[0..8].copy_from_slice(&STATE_MAGIC);
        b[8..12].copy_from_slice(&self.version.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..20].copy_from_slice(&kv_format_to_u32(self.kv_format).to_le_bytes());
        b[20..24].copy_from_slice(&self.num_layers.to_le_bytes());
        b[24..28].copy_from_slice(&self.parallel_slots.to_le_bytes());
        b[28..32].copy_from_slice(&self.tp_size.to_le_bytes());
        b[32..40].copy_from_slice(&self.max_context.to_le_bytes());
        b[40..48].copy_from_slice(&self.yarn_factor_bits.to_le_bytes());
        b[48..56].copy_from_slice(&self.created_unix.to_le_bytes());
        b[56..88].copy_from_slice(&self.state_fingerprint);
        b[88..92].copy_from_slice(&self.num_hot_slots.to_le_bytes());
        b[92..96].copy_from_slice(&self.num_sys_prefix_entries.to_le_bytes());
        b[96..100].copy_from_slice(&self.num_shadow_entries.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < STATE_HEADER_BYTES {
            return Err(format!(
                "truncated VTKV0001 header ({} < {STATE_HEADER_BYTES} bytes)",
                b.len()
            ));
        }
        if b[0..8] != STATE_MAGIC {
            return Err("invalid state snapshot magic (expected VTKV0001)".to_string());
        }
        let version = u32::from_le_bytes(b[8..12].try_into().unwrap());
        if version != STATE_VERSION {
            return Err(format!(
                "unsupported VTKV0001 version {version} (expected {STATE_VERSION})"
            ));
        }
        let flags = u32::from_le_bytes(b[12..16].try_into().unwrap());
        let kv_format = kv_format_from_u32(u32::from_le_bytes(b[16..20].try_into().unwrap()))?;
        let num_layers = u32::from_le_bytes(b[20..24].try_into().unwrap());
        let parallel_slots = u32::from_le_bytes(b[24..28].try_into().unwrap());
        let tp_size = u32::from_le_bytes(b[28..32].try_into().unwrap());
        let max_context = u64::from_le_bytes(b[32..40].try_into().unwrap());
        let yarn_factor_bits = u64::from_le_bytes(b[40..48].try_into().unwrap());
        let created_unix = u64::from_le_bytes(b[48..56].try_into().unwrap());
        let mut state_fingerprint = [0u8; 32];
        state_fingerprint.copy_from_slice(&b[56..88]);
        let num_hot_slots = u32::from_le_bytes(b[88..92].try_into().unwrap());
        let num_sys_prefix_entries = u32::from_le_bytes(b[92..96].try_into().unwrap());
        let num_shadow_entries = u32::from_le_bytes(b[96..100].try_into().unwrap());
        if b[100..128].iter().any(|&v| v != 0) {
            return Err("non-zero VTKV0001 reserved header bytes".to_string());
        }
        if num_hot_slots > 64 || num_sys_prefix_entries > 1024 || num_shadow_entries > 1024 {
            return Err(format!(
                "implausible VTKV0001 counts: slots={num_hot_slots} sys={num_sys_prefix_entries} shadow={num_shadow_entries}"
            ));
        }
        Ok(Self {
            version,
            flags,
            kv_format,
            num_layers,
            parallel_slots,
            tp_size,
            max_context,
            yarn_factor_bits,
            created_unix,
            state_fingerprint,
            num_hot_slots,
            num_sys_prefix_entries,
            num_shadow_entries,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvStateSlotSnapshot {
    pub slot_id: usize,
    pub prompt_len: usize,
    pub last_tick: u64,
    pub focus_milli: i32,
    pub brain_name: Option<String>,
    pub container: Arc<BrainContainer>,
    pub ckpt: Option<ShadowCheckpoint>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvStateCacheSnapshot {
    pub prompt_len: usize,
    pub container: Arc<BrainContainer>,
    pub ckpt: Option<ShadowCheckpoint>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvStateSnapshot {
    pub header: KvStateHeader,
    pub slots: Vec<KvStateSlotSnapshot>,
    pub sys_prefixes: Vec<KvStateCacheSnapshot>,
    pub shadows: Vec<KvStateCacheSnapshot>,
}

fn write_ckpt_into_hasher<W: Write>(
    hw: &mut HashingWriter<W>,
    ckpt: Option<&ShadowCheckpoint>,
) -> Result<(), String> {
    let Some(ck) = ckpt else {
        hw.write_hashed(&[0u8])?;
        return Ok(());
    };
    hw.write_hashed(&[1u8])?;
    hw.write_hashed(&(ck.ckpt_pos as u64).to_le_bytes())?;
    hw.write_hashed(&(ck.ckpt_token_ids.len() as u64).to_le_bytes())?;
    for &tid in &ck.ckpt_token_ids {
        hw.write_hashed(&tid.to_le_bytes())?;
    }
    hw.write_hashed(&(ck.ckpt_window_kv.len() as u64).to_le_bytes())?;
    if !ck.ckpt_window_kv.is_empty() {
        hw.write_hashed(&ck.ckpt_window_kv)?;
    }
    for s in 0..3 {
        let (ref kv_st, ref sc_st) = ck.ckpt_comp_states[s];
        hw.write_hashed(&(kv_st.len() as u32).to_le_bytes())?;
        if !kv_st.is_empty() {
            hw.write_hashed(kv_st)?;
        }
        hw.write_hashed(&(sc_st.len() as u32).to_le_bytes())?;
        if !sc_st.is_empty() {
            hw.write_hashed(sc_st)?;
        }
    }
    hw.write_hashed(&(ck.anchors.len() as u32).to_le_bytes())?;
    for a in &ck.anchors {
        hw.write_hashed(&(a.pos as u64).to_le_bytes())?;
        hw.write_hashed(&[a.valid_layers])?;
        hw.write_hashed(&(a.window_kv.len() as u64).to_le_bytes())?;
        if !a.window_kv.is_empty() {
            hw.write_hashed(&a.window_kv)?;
        }
        for s in 0..3 {
            let (ref kv_st, ref sc_st) = a.comp_states[s];
            hw.write_hashed(&(kv_st.len() as u32).to_le_bytes())?;
            if !kv_st.is_empty() {
                hw.write_hashed(kv_st)?;
            }
            hw.write_hashed(&(sc_st.len() as u32).to_le_bytes())?;
            if !sc_st.is_empty() {
                hw.write_hashed(sc_st)?;
            }
        }
    }
    Ok(())
}

fn read_ckpt_from_hasher<R: Read>(hr: &mut HashingReader<R>) -> Result<Option<ShadowCheckpoint>, String> {
    let tag = hr.read_u8()?;
    if tag == 0 {
        return Ok(None);
    }
    if tag != 1 {
        return Err(format!("invalid VTKV0001 checkpoint tag {tag}"));
    }
    let ckpt_pos = hr.read_u64()? as usize;
    let tok_len = hr.read_u64()? as usize;
    let tok_bytes = tok_len
        .checked_mul(4)
        .ok_or_else(|| "VTKV0001 ckpt_token_ids overflow".to_string())?;
    let mut tok_raw = vec![0u8; tok_bytes];
    if !tok_raw.is_empty() {
        hr.read_exact_hashed(&mut tok_raw)?;
    }
    let mut ckpt_token_ids = Vec::with_capacity(tok_len);
    for ch in tok_raw.chunks_exact(4) {
        ckpt_token_ids.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    let win_len = hr.read_u64()? as usize;
    let mut ckpt_window_kv = vec![0u8; win_len];
    if win_len > 0 {
        hr.read_exact_hashed(&mut ckpt_window_kv)?;
    }
    let mut ckpt_comp_states: [(Vec<u8>, Vec<u8>); 3] = Default::default();
    for s in 0..3 {
        let kl = hr.read_u32()? as usize;
        if kl != 0 && kl != COMP_STATE_BYTES {
            return Err(format!("invalid VTKV0001 ckpt comp_state[{s}].kv len {kl}"));
        }
        let mut kb = vec![0u8; kl];
        if kl > 0 {
            hr.read_exact_hashed(&mut kb)?;
        }
        let sl = hr.read_u32()? as usize;
        if sl != 0 && sl != COMP_STATE_BYTES {
            return Err(format!("invalid VTKV0001 ckpt comp_state[{s}].sc len {sl}"));
        }
        let mut sb = vec![0u8; sl];
        if sl > 0 {
            hr.read_exact_hashed(&mut sb)?;
        }
        ckpt_comp_states[s] = (kb, sb);
    }
    let n_anchors = hr.read_u32()? as usize;
    if n_anchors > 256 {
        return Err(format!("implausible VTKV0001 anchor count {n_anchors}"));
    }
    let mut anchors = Vec::with_capacity(n_anchors);
    for _ in 0..n_anchors {
        let pos = hr.read_u64()? as usize;
        let valid_layers = hr.read_u8()?;
        let aw_len = hr.read_u64()? as usize;
        let mut window_kv = vec![0u8; aw_len];
        if aw_len > 0 {
            hr.read_exact_hashed(&mut window_kv)?;
        }
        let mut comp_states: [(Vec<u8>, Vec<u8>); 3] = Default::default();
        for s in 0..3 {
            let kl = hr.read_u32()? as usize;
            if kl != 0 && kl != COMP_STATE_BYTES {
                return Err(format!("invalid VTKV0001 anchor comp_state[{s}].kv len {kl}"));
            }
            let mut kb = vec![0u8; kl];
            if kl > 0 {
                hr.read_exact_hashed(&mut kb)?;
            }
            let sl = hr.read_u32()? as usize;
            if sl != 0 && sl != COMP_STATE_BYTES {
                return Err(format!("invalid VTKV0001 anchor comp_state[{s}].sc len {sl}"));
            }
            let mut sb = vec![0u8; sl];
            if sl > 0 {
                hr.read_exact_hashed(&mut sb)?;
            }
            comp_states[s] = (kb, sb);
        }
        anchors.push(ShadowAnchor {
            pos,
            valid_layers,
            window_kv,
            comp_states,
        });
    }
    Ok(Some(ShadowCheckpoint {
        ckpt_pos,
        ckpt_token_ids,
        ckpt_window_kv,
        ckpt_comp_states,
        anchors,
    }))
}

impl KvStateSnapshot {
    pub fn total_hot_tokens(&self) -> usize {
        self.slots.iter().map(|s| s.container.header.pos as usize).sum()
    }

    fn write_to_stream<W: Write>(&self, writer: W) -> Result<(u64, [u8; 32], W), String> {
        let mut hdr = self.header.clone();
        hdr.num_hot_slots = self.slots.len() as u32;
        hdr.num_sys_prefix_entries = self.sys_prefixes.len() as u32;
        hdr.num_shadow_entries = self.shadows.len() as u32;
        let mut flags = 0u32;
        if !self.sys_prefixes.is_empty() {
            flags |= STATE_FLAG_HAS_SYS_PREFIX;
        }
        if !self.shadows.is_empty() {
            flags |= STATE_FLAG_HAS_SHADOW_CACHE;
        }
        hdr.flags = flags;

        let mut hw = HashingWriter::new(writer);
        hw.write_hashed(&hdr.to_bytes())?;

        for sl in &self.slots {
            hw.write_hashed(&(sl.slot_id as u32).to_le_bytes())?;
            hw.write_hashed(&(sl.prompt_len as u64).to_le_bytes())?;
            hw.write_hashed(&sl.last_tick.to_le_bytes())?;
            hw.write_hashed(&sl.focus_milli.to_le_bytes())?;
            let bname = sl.brain_name.as_deref().unwrap_or("");
            hw.write_hashed(&(bname.len() as u32).to_le_bytes())?;
            if !bname.is_empty() {
                hw.write_hashed(bname.as_bytes())?;
            }
            sl.container.write_body_into_hasher(&mut hw)?;
            write_ckpt_into_hasher(&mut hw, sl.ckpt.as_ref())?;
        }
        for sp in &self.sys_prefixes {
            hw.write_hashed(&(sp.prompt_len as u64).to_le_bytes())?;
            sp.container.write_body_into_hasher(&mut hw)?;
            write_ckpt_into_hasher(&mut hw, sp.ckpt.as_ref())?;
        }
        for sh in &self.shadows {
            hw.write_hashed(&(sh.prompt_len as u64).to_le_bytes())?;
            sh.container.write_body_into_hasher(&mut hw)?;
            write_ckpt_into_hasher(&mut hw, sh.ckpt.as_ref())?;
        }
        hw.finish_with_sha256()
    }

    fn read_from_stream<R: Read>(
        reader: R,
        total_len: u64,
        expected_fp: Option<&KvStateFingerprint>,
    ) -> Result<(Self, [u8; 32]), String> {
        let min_bytes = (STATE_HEADER_BYTES + BRAIN_SHA256_BYTES) as u64;
        if total_len < min_bytes {
            return Err(format!(
                "VTKV0001 file too small ({total_len} < {min_bytes} bytes)"
            ));
        }
        let payload_limit = total_len - BRAIN_SHA256_BYTES as u64;
        let mut hr = HashingReader::new(reader, payload_limit);

        let mut hdr_b = [0u8; STATE_HEADER_BYTES];
        hr.read_exact_hashed(&mut hdr_b)?;
        let header = KvStateHeader::from_bytes(&hdr_b)?;
        if let Some(fp) = expected_fp {
            fp.verify_header(&header)?;
        }
        let brain_fp = expected_fp.map(|fp| &fp.brain_fp);

        let mut slots = Vec::with_capacity(header.num_hot_slots as usize);
        for _ in 0..header.num_hot_slots {
            let slot_id = hr.read_u32()? as usize;
            let prompt_len = hr.read_u64()? as usize;
            let last_tick = hr.read_u64()?;
            let focus_milli = hr.read_u32()? as i32;
            let bname_len = hr.read_u32()? as usize;
            if bname_len > 256 {
                return Err(format!("VTKV0001 brain_name too long ({bname_len})"));
            }
            let brain_name = if bname_len > 0 {
                let mut nb = vec![0u8; bname_len];
                hr.read_exact_hashed(&mut nb)?;
                Some(
                    String::from_utf8(nb)
                        .map_err(|e| format!("invalid UTF-8 in VTKV0001 brain_name: {e}"))?,
                )
            } else {
                None
            };
            let container = Arc::new(BrainContainer::read_body_from_hasher(&mut hr, brain_fp)?);
            let ckpt = read_ckpt_from_hasher(&mut hr)?;
            slots.push(KvStateSlotSnapshot {
                slot_id,
                prompt_len,
                last_tick,
                focus_milli,
                brain_name,
                container,
                ckpt,
            });
        }

        let mut sys_prefixes = Vec::with_capacity(header.num_sys_prefix_entries as usize);
        for _ in 0..header.num_sys_prefix_entries {
            let prompt_len = hr.read_u64()? as usize;
            let container = Arc::new(BrainContainer::read_body_from_hasher(&mut hr, brain_fp)?);
            let ckpt = read_ckpt_from_hasher(&mut hr)?;
            sys_prefixes.push(KvStateCacheSnapshot {
                prompt_len,
                container,
                ckpt,
            });
        }

        let mut shadows = Vec::with_capacity(header.num_shadow_entries as usize);
        for _ in 0..header.num_shadow_entries {
            let prompt_len = hr.read_u64()? as usize;
            let container = Arc::new(BrainContainer::read_body_from_hasher(&mut hr, brain_fp)?);
            let ckpt = read_ckpt_from_hasher(&mut hr)?;
            shadows.push(KvStateCacheSnapshot {
                prompt_len,
                container,
                ckpt,
            });
        }

        let digest = hr.verify_trailer()?;
        Ok((
            Self {
                header,
                slots,
                sys_prefixes,
                shadows,
            },
            digest,
        ))
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let (_, _, _) = self.write_to_stream(&mut out)?;
        Ok(out)
    }

    pub fn from_bytes_verified(
        bytes: &[u8],
        expected_fp: Option<&KvStateFingerprint>,
    ) -> Result<(Self, [u8; 32]), String> {
        let cur = std::io::Cursor::new(bytes);
        Self::read_from_stream(cur, bytes.len() as u64, expected_fp)
    }

    /// Atomically persist `"VTKV0001"` snapshot (`tmp + sync_all + rename`, zero partial/corrupt files!).
    pub fn save_atomic(&self, path: &Path) -> Result<(u64, [u8; 32]), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create state dir {}: {e}", parent.display()))?;
            }
        }
        let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = path.with_extension(format!("vtkv.tmp.{}.{seq}", std::process::id()));
        let file = File::create(&tmp_path)
            .map_err(|e| format!("create temp state file {}: {e}", tmp_path.display()))?;
        let bw = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let res = self.write_to_stream(bw);
        let (written, digest, bw) = match res {
            Ok(v) => v,
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(e);
            }
        };
        let file = bw
            .into_inner()
            .map_err(|e| format!("flush temp state file {}: {e}", tmp_path.display()))?;
        if let Err(e) = file.sync_all() {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("sync temp state file {}: {e}", tmp_path.display()));
        }
        drop(file);
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!(
                "atomic rename {} -> {}: {e}",
                tmp_path.display(),
                path.display()
            ));
        }
        Ok((written, digest))
    }

    /// Stream-read and strictly verify a `"VTKV0001"` file on disk (fingerprint + full SHA-256).
    pub fn load_from_file_verified(
        path: &Path,
        expected_fp: Option<&KvStateFingerprint>,
    ) -> Result<(Self, [u8; 32]), String> {
        let meta = fs::metadata(path)
            .map_err(|e| format!("stat state file {}: {e}", path.display()))?;
        let file = File::open(path)
            .map_err(|e| format!("open state file {}: {e}", path.display()))?;
        let br = BufReader::with_capacity(4 * 1024 * 1024, file);
        Self::read_from_stream(br, meta.len(), expected_fp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_nist_vectors() {
        // FIPS 180-4 official test vectors
        assert_eq!(
            sha256_hex(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(&sha256_bytes(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Streaming update across arbitrary chunk boundaries matches one-shot on 1,000,000 × 'a'
        let mut h = Sha256::new();
        let chunk = [b'a'; 137];
        let mut rem = 1_000_000usize;
        while rem > 0 {
            let n = rem.min(chunk.len());
            h.update(&chunk[..n]);
            rem -= n;
        }
        assert_eq!(
            sha256_hex(&h.finalize()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn test_brain_name_validation_rejects_traversal() {
        assert_eq!(validate_brain_name("ops-cluster_01").unwrap(), "ops-cluster_01");
        assert_eq!(validate_brain_name("ops.brain").unwrap(), "ops");
        assert!(validate_brain_name("").is_err());
        assert!(validate_brain_name("../etc/passwd").is_err());
        assert!(validate_brain_name("a/b").is_err());
        assert!(validate_brain_name("a\\b").is_err());
        assert!(validate_brain_name(".hidden").is_err());
        assert!(validate_brain_name("foo..bar").is_err());
        assert!(validate_brain_name("bad space").is_err());
    }

    fn make_synthetic_container(kv_format: KvFormat, pos: usize, yarn: f64) -> (BrainContainer, BrainFingerprint) {
        let fp = BrainFingerprint::compute("DeepSeek-V4.1-Flash-1214", "mxfp4-safetensors", 40, kv_format, yarn);
        let win_len = pos.min(WINDOW_SIZE);
        let clens: [u64; 4] = [
            (pos / 2) as u64,
            (pos / 2) as u64,
            (pos / 2) as u64,
            pos as u64,
        ];
        let mut rng = 0xB4A1_1234_5678_9ABCu64 ^ (kv_format_to_u32(kv_format) as u64);
        let mut next_b = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 56) as u8
        };
        let token_ids: Vec<u32> = (0..pos).map(|i| ((i * 7919 + 17) % 128_000) as u32).collect();
        let window_kv: Vec<u8> = (0..(TOTAL_LAYERS * win_len * HEAD_DIM * 2))
            .map(|_| next_b())
            .collect();
        let comp_states: [(Vec<u8>, Vec<u8>); 3] = std::array::from_fn(|_| {
            (
                (0..COMP_STATE_BYTES).map(|_| next_b()).collect(),
                (0..COMP_STATE_BYTES).map(|_| next_b()).collect(),
            )
        });
        let kv_stride = kv_format.bytes_per_kv_vec();
        let compress_kv: [Vec<u8>; 4] = std::array::from_fn(|s| {
            let n = (clens[s] as usize) * kv_stride;
            (0..n).map(|_| next_b()).collect()
        });
        let index_k: [BrainIndexKBank; 4] = std::array::from_fn(|s| {
            let cl = clens[s] as usize;
            if cl == 0 {
                BrainIndexKBank::Empty
            } else if matches!(kv_format, KvFormat::Fp4 | KvFormat::TurboQuant) {
                BrainIndexKBank::Mxfp4 {
                    w: (0..cl * 64).map(|_| next_b()).collect(),
                    s: (0..cl * 4).map(|_| next_b()).collect(),
                }
            } else {
                BrainIndexKBank::Fp16((0..cl * INDEX_HEAD_DIM * 2).map(|_| next_b()).collect())
            }
        });
        let flags = BRAIN_FLAG_HAS_MTP_WINDOWS
            | if matches!(kv_format, KvFormat::Fp4 | KvFormat::TurboQuant) {
                BRAIN_FLAG_HAS_MXFP4_INDEX_K
            } else {
                BRAIN_FLAG_HAS_FP16_INDEX_K
            };
        let meta_json = "{\"name\":\"test-brain\",\"description\":\"unit\"}".to_string();
        let header = BrainHeader {
            version: BRAIN_VERSION,
            flags,
            kv_format,
            num_layers: 40,
            num_win_layers: TOTAL_LAYERS as u32,
            window_len: win_len as u32,
            pos: pos as u64,
            created_unix: 1_767_000_000,
            yarn_factor_bits: fp.yarn_factor_bits,
            model_fingerprint: fp.model_fingerprint,
            compress_lens: clens,
            meta_json_len: meta_json.len() as u32,
        };
        (
            BrainContainer {
                header,
                meta_json,
                token_ids,
                window_kv,
                comp_states,
                compress_kv,
                index_k,
            },
            fp,
        )
    }

    #[test]
    fn test_vtbrn001_roundtrip_byte_exact_and_sha256_corruption_rejection() {
        for fmt in [KvFormat::Fp4, KvFormat::TurboQuant, KvFormat::Fp16, KvFormat::Int8] {
            let (orig, fp) = make_synthetic_container(fmt, 17, 16.0);
            let raw = orig.to_bytes().expect("serialize");
            assert_eq!(&raw[0..8], &BRAIN_MAGIC);

            // 1. In-memory byte-exact round-trip
            let (loaded, dig) = BrainContainer::from_bytes_verified(&raw, Some(&fp)).expect("verify ok");
            assert_eq!(loaded, orig, "byte-exact roundtrip failed for {:?}", fmt);
            assert_eq!(dig, sha256_bytes(&raw[..raw.len() - 32]));

            // 2. Corrupted byte in header, middle of payload, and trailing SHA-256 MUST ALL be rejected!
            for &flip_idx in &[12usize, raw.len() / 2, raw.len() - 1] {
                let mut bad = raw.clone();
                bad[flip_idx] ^= 0x01;
                let err = BrainContainer::from_bytes_verified(&bad, Some(&fp)).unwrap_err();
                assert!(
                    err.contains("SHA-256"),
                    "flip at {flip_idx} must trigger SHA-256 rejection, got: {err}"
                );
            }

            // 3. Disk atomic save + verified load + fast header inspect
            let tmp_dir = std::env::temp_dir().join(format!(
                "volta_brain_test_{}_{}",
                std::process::id(),
                fmt.as_str()
            ));
            let _ = fs::remove_dir_all(&tmp_dir);
            let p = brain_file_path(tmp_dir.to_str().unwrap(), "unit_ops").unwrap();
            let (written, file_dig) = orig.save_atomic(&p).expect("save_atomic");
            assert_eq!(written as usize, raw.len());
            assert_eq!(file_dig, dig);
            let (from_disk, disk_dig) =
                BrainContainer::load_from_file_verified(&p, Some(&fp)).expect("load_from_file");
            assert_eq!(from_disk, orig);
            assert_eq!(disk_dig, dig);

            let summ = inspect_brain_file(&p, Some(&fp)).expect("inspect");
            assert_eq!(summ.name, "unit_ops");
            assert_eq!(summ.pos, 17);
            assert_eq!(summ.kv_format, fmt);
            assert!(summ.compatible);
            assert_eq!(summ.sha256_hex, sha256_hex(&dig));

            // Flip 1 byte on disk and confirm load_from_file_verified rejects it!
            let mut on_disk = fs::read(&p).unwrap();
            let mid = on_disk.len() / 2;
            on_disk[mid] ^= 0x80;
            fs::write(&p, &on_disk).unwrap();
            let disk_err = BrainContainer::load_from_file_verified(&p, Some(&fp)).unwrap_err();
            assert!(disk_err.contains("SHA-256"), "disk flip must fail SHA-256: {disk_err}");
            let _ = fs::remove_dir_all(&tmp_dir);
        }
    }

    #[test]
    fn test_vtbrn001_model_format_and_yarn_mismatch_rejection() {
        let (orig, _fp) = make_synthetic_container(KvFormat::Fp4, 10, 16.0);
        let raw = orig.to_bytes().unwrap();

        // Wrong kv_format (Fp4 file vs TurboQuant engine)
        let wrong_fmt = BrainFingerprint::compute("DeepSeek-V4.1-Flash-1214", "mxfp4-safetensors", 40, KvFormat::TurboQuant, 16.0);
        let e1 = BrainContainer::from_bytes_verified(&raw, Some(&wrong_fmt)).unwrap_err();
        assert!(e1.contains("kv_format mismatch"), "got: {e1}");

        // Wrong model kind (mxfp4-safetensors vs maya-iq2)
        let wrong_model = BrainFingerprint::compute("DeepSeek-V4.1-Flash-1214", "maya-iq2", 40, KvFormat::Fp4, 16.0);
        let e2 = BrainContainer::from_bytes_verified(&raw, Some(&wrong_model)).unwrap_err();
        assert!(e2.contains("fingerprint mismatch"), "got: {e2}");

        // Wrong YaRN factor (16.0 vs 64.0 for 4M)
        let wrong_yarn = BrainFingerprint::compute("DeepSeek-V4.1-Flash-1214", "mxfp4-safetensors", 40, KvFormat::Fp4, 64.0);
        let e3 = BrainContainer::from_bytes_verified(&raw, Some(&wrong_yarn)).unwrap_err();
        assert!(e3.contains("yarn_factor mismatch"), "got: {e3}");

        // Wrong layer count (40 vs 20)
        let wrong_layers = BrainFingerprint::compute("DeepSeek-V4.1-Flash-1214", "mxfp4-safetensors", 20, KvFormat::Fp4, 16.0);
        let e4 = BrainContainer::from_bytes_verified(&raw, Some(&wrong_layers)).unwrap_err();
        assert!(e4.contains("fingerprint mismatch") || e4.contains("num_layers mismatch"), "got: {e4}");
    }

    #[test]
    fn test_tp_portable_mxfp4_ik_gather_scatter_and_ring_runs() {
        // Save from TP=4 -> reload into TP=1, TP=2, TP=4 -> 100% identical!
        let clen = 73usize;
        let global_w: Vec<u8> = (0..clen * 64).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let global_s: Vec<u8> = (0..clen * 4).map(|i| (120 + (i % 15)) as u8).collect();

        for &tp in &[1usize, 2, 4] {
            let mut rw = Vec::with_capacity(tp);
            let mut rs = Vec::with_capacity(tp);
            for r in 0..tp {
                let (lw, ls) = scatter_sharded_mxfp4_ik(clen, &global_w, &global_s, tp, r).unwrap();
                rw.push(lw);
                rs.push(ls);
            }
            let (gw, gs) = gather_sharded_mxfp4_ik(clen, &rw, &rs).unwrap();
            assert_eq!(gw, global_w, "TP={tp} w roundtrip mismatch");
            assert_eq!(gs, global_s, "TP={tp} s roundtrip mismatch");
        }

        // Verify live_window_ring_runs across wrap boundary (WINDOW_RING_CAP = 1024, WINDOW_SIZE = 128)
        assert_eq!(live_window_ring_runs(0), [(0, 0), (0, 0)]);
        assert_eq!(live_window_ring_runs(50), [(0, 50), (0, 0)]);
        assert_eq!(live_window_ring_runs(1024), [(896, 128), (0, 0)]);
        // pos = 1040 -> live logical [912..1040): ring [912..1024) (112 slots) + ring [0..16) (16 slots)
        assert_eq!(live_window_ring_runs(1040), [(912, 112), (0, 16)]);
    }

    #[test]
    fn test_pr29_kv_shadow_cache_spill_restore_lru_and_fingerprint_validation() {
        let (c1, fp) = make_synthetic_container(KvFormat::Fp4, 64, 16.0);
        let (mut c1_turn2, _) = make_synthetic_container(KvFormat::Fp4, 68, 16.0);
        c1_turn2.token_ids[..64].copy_from_slice(&c1.token_ids);
        let one_size = c1.approx_ram_bytes();
        let cap_two = c1_turn2.approx_ram_bytes() + one_size + 4096;

        // 1. Below min_tokens must be ignored; disabled (max_bytes=0) must be ignored.
        let mut disabled = KvShadowCache::new(0, 32);
        assert!(!disabled.spill(Arc::new(c1.clone()), 60, None));
        let mut cache = KvShadowCache::new(cap_two, 32);
        let (small, _) = make_synthetic_container(KvFormat::Fp4, 16, 16.0);
        assert!(!cache.spill(Arc::new(small), 14, None));
        assert_eq!(cache.stats().entries, 0);

        // 2. Spill with optional stripped-<think> checkpoint and verify BOTH full & checkpoint hits!
        let ckpt = ShadowCheckpoint {
            ckpt_pos: 50,
            ckpt_token_ids: c1.token_ids[..50].to_vec(),
            ckpt_window_kv: vec![0xAB; 128],
            ckpt_comp_states: Default::default(),
            anchors: Vec::new(),
        };
        assert!(cache.spill(Arc::new(c1.clone()), 52, Some(ckpt.clone())));
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().spills, 1);

        // Full exact continuation (`len = 64 + 5`)
        let mut cont_full = c1.token_ids.clone();
        cont_full.extend_from_slice(&[999, 1000, 1001, 1002, 1003]);
        let (hit_c, hit_ck, matched) = cache
            .lookup_best_prefix(&cont_full, &fp)
            .expect("full continuation must hit");
        assert_eq!(matched, 64);
        assert_eq!(*hit_c, c1);
        assert_eq!(hit_ck, Some(ckpt.clone()));

        // Stripped-<think> continuation matching `ckpt_pos = 50` (diverges at token 50!)
        let mut cont_stripped = c1.token_ids[..50].to_vec();
        cont_stripped.extend_from_slice(&[77777, 88888, 99999]);
        let (_, _, matched_ck) = cache
            .lookup_best_prefix(&cont_stripped, &fp)
            .expect("stripped-<think> checkpoint continuation must hit");
        assert_eq!(matched_ck, 50);

        // Mismatched fingerprint (e.g. TurboQuant vs Fp4 or different YaRN) MUST NOT match!
        let wrong_fp = BrainFingerprint::compute(
            "DeepSeek-V4.1-Flash-1214",
            "mxfp4-safetensors",
            40,
            KvFormat::TurboQuant,
            16.0,
        );
        assert!(cache.lookup_best_prefix(&cont_full, &wrong_fp).is_none());

        // Superseding longer turn of same conversation replaces older turn without bloating entry count!
        assert!(cache.spill(Arc::new(c1_turn2.clone()), 66, None));
        assert_eq!(cache.stats().entries, 1, "longer turn must supersede earlier prefix!");

        // 3. Bounded LRU eviction: cap holds at most 2 entries -> spilling 2 unrelated sessions evicts oldest!
        let (mut c2, _) = make_synthetic_container(KvFormat::Fp4, 64, 16.0);
        c2.token_ids[0] ^= 0x1234;
        let (mut c3, _) = make_synthetic_container(KvFormat::Fp4, 64, 16.0);
        c3.token_ids[0] ^= 0x5678;
        assert!(cache.spill(Arc::new(c2.clone()), 60, None));
        assert_eq!(cache.stats().entries, 2);
        // Touch c1_turn2 so c2 becomes LRU!
        let mut q1 = c1_turn2.token_ids.clone();
        q1.push(42);
        assert!(cache.lookup_best_prefix(&q1, &fp).is_some());
        // Spill c3 -> MUST evict c2 (LRU), keeping c1_turn2 and c3!
        assert!(cache.spill(Arc::new(c3.clone()), 60, None));
        assert_eq!(cache.stats().entries, 2);
        assert!(cache.stats().bytes <= cache.max_bytes());
        assert_eq!(cache.stats().evictions, 1);
        let mut q2 = c2.token_ids.clone();
        q2.push(1);
        let mut q3 = c3.token_ids.clone();
        q3.push(1);
        assert!(cache.lookup_best_prefix(&q2, &fp).is_none(), "LRU c2 must have been evicted");
        assert!(cache.lookup_best_prefix(&q1, &fp).is_some(), "hot c1_turn2 must remain");
        assert!(cache.lookup_best_prefix(&q3, &fp).is_some(), "new c3 must remain");
    }

    #[test]
    fn test_pr30_system_prefix_cache_exact_non_superseding_and_isolation() {
        let (c_short, fp) = make_synthetic_container(KvFormat::Fp4, 64, 16.0);
        let (mut c_long, _) = make_synthetic_container(KvFormat::Fp4, 96, 16.0);
        c_long.token_ids[..64].copy_from_slice(&c_short.token_ids[..]);

        let cap = c_short.approx_ram_bytes() + c_long.approx_ram_bytes() + 4096;
        let mut sys = KvShadowCache::new_exact_prefix(cap, 32);
        assert!(sys.spill(Arc::new(c_short.clone()), 64, None));
        assert!(sys.spill(Arc::new(c_long.clone()), 96, None));
        // Exact-prefix mode MUST preserve both shorter & longer system headers simultaneously!
        assert_eq!(sys.stats().entries, 2);
        assert!(sys.has_exact_prefix(&c_short.token_ids, &fp));
        assert!(sys.has_exact_prefix(&c_long.token_ids, &fp));

        let mut req_short = c_short.token_ids.clone();
        req_short.extend_from_slice(&[70001, 70002]);
        let mut req_long = c_long.token_ids.clone();
        req_long.extend_from_slice(&[80001, 80002]);
        assert_eq!(sys.lookup_best_prefix(&req_short, &fp).unwrap().2, 64);
        assert_eq!(sys.lookup_best_prefix(&req_long, &fp).unwrap().2, 96);

        // Wrong fingerprint NEVER hits
        let bad_fp = BrainFingerprint::compute("DeepSeek-V4.1-Flash-1214", "mxfp4-safetensors", 40, KvFormat::Fp16, 16.0);
        assert!(!sys.has_exact_prefix(&c_short.token_ids, &bad_fp));
        assert!(sys.lookup_best_prefix(&req_short, &bad_fp).is_none());
    }

    #[test]
    fn test_pr31_shadow_cache_partial_lcp_anchors_and_ram_bound() {
        let (c_long, fp) = make_synthetic_container(KvFormat::Fp4, 256, 16.0);
        let ckpt = ShadowCheckpoint {
            ckpt_pos: 240,
            ckpt_token_ids: c_long.token_ids[..240].to_vec(),
            ckpt_window_kv: vec![0x11; 256],
            ckpt_comp_states: Default::default(),
            anchors: vec![
                ShadowAnchor { pos: 64, valid_layers: TOTAL_LAYERS as u8, window_kv: vec![0x22; 128], comp_states: Default::default() },
                ShadowAnchor { pos: 128, valid_layers: TOTAL_LAYERS as u8, window_kv: vec![0x33; 128], comp_states: Default::default() },
                ShadowAnchor { pos: 192, valid_layers: TOTAL_LAYERS as u8, window_kv: vec![0x44; 128], comp_states: Default::default() },
            ],
        };
        let cap = c_long.approx_ram_bytes() + ckpt.approx_ram_bytes() + 4096;
        let mut cache = KvShadowCache::new(cap, 64);
        assert!(cache.spill(Arc::new(c_long.clone()), 242, Some(ckpt)));
        assert!(cache.stats().bytes <= cache.max_bytes());

        // Compaction query sharing first 150 tokens with c_long (256) -> hits anchor at 128!
        let mut compacted = c_long.token_ids[..150].to_vec();
        compacted.extend_from_slice(&[900_001, 900_002, 900_003]);
        // Exact prefix lookup misses (256 and 240 > 150), partial-LCP lookup hits anchor 128!
        assert!(cache.lookup_best_prefix(&compacted, &fp).is_none());
        let (_, hit_ck, matched) = cache
            .lookup_best_partial_prefix(&compacted, &fp, 100)
            .expect("partial-LCP compaction query must hit anchor 128");
        assert_eq!(matched, 128);
        assert_eq!(hit_ck.unwrap().anchors.len(), 3);

        // Below `min_lcp` (e.g. only 80 tokens shared when min_lcp = 100) -> misses cleanly!
        let mut small_overlap = c_long.token_ids[..80].to_vec();
        small_overlap.extend_from_slice(&[888_001, 888_002]);
        assert!(cache.lookup_best_partial_prefix(&small_overlap, &fp, 100).is_none());
    }

    #[test]
    fn test_pr35_vtkv0001_roundtrip_tamper_and_fingerprint_rejection() {
        let (c0, bfp) = make_synthetic_container(KvFormat::Fp4, 96, 16.0);
        let (mut c1, _) = make_synthetic_container(KvFormat::Fp4, 160, 16.0);
        c1.token_ids[0] ^= 0x55AA;
        let (c_sys, _) = make_synthetic_container(KvFormat::Fp4, 64, 16.0);
        let (mut c_sh, _) = make_synthetic_container(KvFormat::Fp4, 128, 16.0);
        c_sh.token_ids[0] ^= 0x33CC;

        let fp = KvStateFingerprint::compute(bfp.clone(), "resident", 1_048_576, 4);
        let ckpt = ShadowCheckpoint {
            ckpt_pos: 140,
            ckpt_token_ids: c1.token_ids[..140].to_vec(),
            ckpt_window_kv: vec![0x5A; 256],
            ckpt_comp_states: Default::default(),
            anchors: vec![
                ShadowAnchor {
                    pos: 64,
                    valid_layers: 20, // OBS-20 CED encoder-only anchor!
                    window_kv: vec![0xE2; 128],
                    comp_states: Default::default(),
                },
                ShadowAnchor {
                    pos: 128,
                    valid_layers: TOTAL_LAYERS as u8, // Full 43L anchor!
                    window_kv: vec![0xF4; 256],
                    comp_states: Default::default(),
                },
            ],
        };
        let snap = KvStateSnapshot {
            header: KvStateHeader {
                version: STATE_VERSION,
                flags: STATE_FLAG_HAS_SYS_PREFIX | STATE_FLAG_HAS_SHADOW_CACHE,
                kv_format: KvFormat::Fp4,
                num_layers: 40,
                parallel_slots: 4,
                tp_size: 4,
                max_context: 1_048_576,
                yarn_factor_bits: bfp.yarn_factor_bits,
                created_unix: 1_798_570_000,
                state_fingerprint: fp.state_fingerprint,
                num_hot_slots: 2,
                num_sys_prefix_entries: 1,
                num_shadow_entries: 1,
            },
            slots: vec![
                KvStateSlotSnapshot {
                    slot_id: 0,
                    prompt_len: 80,
                    last_tick: 11,
                    focus_milli: 0,
                    brain_name: None,
                    container: Arc::new(c0),
                    ckpt: None,
                },
                KvStateSlotSnapshot {
                    slot_id: 2,
                    prompt_len: 144,
                    last_tick: 42,
                    focus_milli: 750,
                    brain_name: Some("sre-prod".into()),
                    container: Arc::new(c1),
                    ckpt: Some(ckpt),
                },
            ],
            sys_prefixes: vec![KvStateCacheSnapshot {
                prompt_len: 64,
                container: Arc::new(c_sys),
                ckpt: None,
            }],
            shadows: vec![KvStateCacheSnapshot {
                prompt_len: 120,
                container: Arc::new(c_sh),
                ckpt: None,
            }],
        };
        assert_eq!(snap.total_hot_tokens(), 96 + 160);

        let tmp = std::env::temp_dir().join(format!("pr35_vtkv_unit_{}.vtkv", std::process::id()));
        let (written, sha_save) = snap.save_atomic(&tmp).expect("save_atomic VTKV0001");
        let (loaded, sha_load) =
            KvStateSnapshot::load_from_file_verified(&tmp, Some(&fp)).expect("load_from_file_verified");
        let _ = fs::remove_file(&tmp);
        assert_eq!(sha_save, sha_load);
        assert_eq!(loaded, snap);
        assert_eq!(loaded.slots[1].ckpt.as_ref().unwrap().anchors[0].valid_layers, 20);
        assert_eq!(loaded.slots[1].ckpt.as_ref().unwrap().anchors[1].valid_layers, TOTAL_LAYERS as u8);
        assert_eq!(loaded.slots[1].focus_milli, 750);
        assert_eq!(loaded.slots[1].brain_name.as_deref(), Some("sre-prod"));
        assert!(written > STATE_HEADER_BYTES as u64);

        // Single-byte tamper in header, payload, and trailing SHA-256 MUST ALL fail!
        let wire = snap.to_bytes().expect("to_bytes");
        for &pos in &[8usize, STATE_HEADER_BYTES + 12, wire.len() - 1] {
            let mut bad = wire.clone();
            bad[pos] ^= 0x01;
            assert!(
                KvStateSnapshot::from_bytes_verified(&bad, Some(&fp)).is_err(),
                "tamper at byte {pos} must be rejected!"
            );
        }

        // Strict fingerprint mismatch checks: max_context, kv_mode, kv_format, yarn_factor, tp_size!
        let fp_bad_ctx = KvStateFingerprint::compute(bfp.clone(), "resident", 262_144, 4);
        let fp_bad_mode = KvStateFingerprint::compute(bfp.clone(), "streaming", 1_048_576, 4);
        let fp_bad_tp = KvStateFingerprint::compute(bfp.clone(), "resident", 1_048_576, 2);
        let bfp_tq = BrainFingerprint::compute("DeepSeek-V4.1-Flash-1214", "mxfp4-safetensors", 40, KvFormat::TurboQuant, 16.0);
        let fp_bad_fmt = KvStateFingerprint::compute(bfp_tq, "resident", 1_048_576, 4);
        for bad_fp in [&fp_bad_ctx, &fp_bad_mode, &fp_bad_tp, &fp_bad_fmt] {
            assert!(KvStateSnapshot::from_bytes_verified(&wire, Some(bad_fp)).is_err());
        }
    }

    #[test]
    fn test_pr47_shadow_cache_cross_tenant_isolation() {
        let (c_a, bfp) = make_synthetic_container(KvFormat::Fp4, 128, 16.0);
        let mut prompt_ext = c_a.token_ids.clone();
        prompt_ext.extend_from_slice(&[9991, 9992, 9993, 9994]);

        let mut cache = KvShadowCache::new(64 * 1024 * 1024, 32);
        assert!(cache.spill_for_tenant(0xAAAA, Arc::new(c_a.clone()), 120, None));
        assert!(cache.has_exact_prefix_for_tenant(0xAAAA, &c_a.token_ids, &bfp));
        assert!(!cache.has_exact_prefix_for_tenant(0xBBBB, &c_a.token_ids, &bfp));

        // Tenant A hits its own exact prefix; Tenant B MUST NEVER hit Tenant A's cached KV!
        assert!(cache.lookup_best_prefix_for_tenant(0xAAAA, &prompt_ext, &bfp).is_some());
        assert!(cache.lookup_best_prefix_for_tenant(0xBBBB, &prompt_ext, &bfp).is_none());
        assert!(cache.lookup_best_partial_prefix_for_tenant(0xBBBB, &prompt_ext, &bfp, 64).is_none());

        // Tenant B spilling the same prompt stores a separate isolated entry and MUST NOT evict/supersede Tenant A.
        assert!(cache.spill_for_tenant(0xBBBB, Arc::new(c_a), 120, None));
        assert_eq!(cache.stats().entries, 2);
        assert!(cache.lookup_best_prefix_for_tenant(0xBBBB, &prompt_ext, &bfp).is_some());
        assert!(cache.lookup_best_prefix_for_tenant(0xAAAA, &prompt_ext, &bfp).is_some());
    }
}
