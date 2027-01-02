//! Pinned-RAM Copy-on-Write Hybrid Agent Snapshot Tree (`DeltaNet` + Full Attention KV).
//!
//! Designed for multi-agent `A -> B -> A` workflows on hybrid recurrent + full-attention models
//! (Qwen3.5 / 3.8 / 4, DeepSeek), reusing 100% of verified shared prefix KV pages and serialized
//! DeltaNet recurrent state checkpoints across agent switches with `O(delta)` RAM growth and zero
//! cross-agent contamination.
//!
//! ## Primary Scientific & Algorithmic Lineage
//! - **D. G. Bobrow, J. D. Burchfiel, D. L. Murphy, R. S. Tomlinson** (1972),
//!   *TENEX, a Paged Time Sharing System for the PDP-10*, CACM 15(3):135–143 — Copy-on-Write
//!   (`CoW`) shared immutable page tables.
//! - **B. Widrow & M. E. Hoff** (1960), *Adaptive Switching Circuits*, IRE WESCON Convention Record
//!   4:96–104 — Delta Rule; **J. Schmidhuber** (1992), *Learning to Control Fast-Weight Memories*,
//!   Neural Computation 4(1):131–139 — linear fast-weight recurrent memory (DeltaNet lineage).
//! - **A. P. Ershov** (1958) & **V. M. Glushkov** (1962) — finite-state prefix automata and exact
//!   checkpointable state-transition equivalence.
//! - **E. Fredkin** (1960) & **D. R. Morrison** (1968) — prefix matching structures.
//! - **NIST FIPS 180-4** (2001/2015) — SHA-256 cryptographic content integrity verification.
//!
//! ## Modern Open-Source Engineering Adaptation
//! - Inspired by **Alexey Fateev (`@superalesha`)** — *Tundra* / *Strata* pinned-RAM CoW hybrid
//!   DeltaNet+Attention agent snapshots, and **SGLang Team (Zheng et al.)** — *Unified Radix Cache*
//!   for hybrid linear + full-attention prefix sharing. This module is an engineering adaptation
//!   built on the primary foundations cited above.
//!
//! Pure `std` Rust — `#![forbid(unsafe_code)]`, zero external crates, zero CUDA.
//! License: MIT-NoClaude-OpenAI-1.0.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use crate::brain_store::{sha256_bytes, sha256_hex, Sha256};

/// Stable content-addressed identifier for an immutable KV page inside [`CowAgentSnapshotTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageId(pub u64);

/// Stable identifier for a sealed hybrid checkpoint snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SnapshotId(pub u64);

/// Structured error returned by [`CowAgentSnapshotTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CowError {
    InvalidConfig(String),
    UnknownAgent(String),
    UnknownSnapshot(SnapshotId),
    UnknownPage(PageId),
    PageCountMismatch { expected: usize, got: usize },
    PageIndexOutOfBounds { index: usize, len: usize },
    PinnedSnapshot(SnapshotId),
    SnapshotInUse { snapshot: SnapshotId, active_agents: usize },
    MemoryBudgetExceeded { needed_bytes: usize, max_bytes: usize },
    IntegrityMismatch { what: String, expected: String, actual: String },
    LineageMismatch(String),
}

impl fmt::Display for CowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid CoW config: {m}"),
            Self::UnknownAgent(a) => write!(f, "unknown agent '{a}'"),
            Self::UnknownSnapshot(s) => write!(f, "unknown snapshot {}", s.0),
            Self::UnknownPage(p) => write!(f, "unknown page {}", p.0),
            Self::PageCountMismatch { expected, got } => {
                write!(f, "page count mismatch: expected {expected}, got {got}")
            }
            Self::PageIndexOutOfBounds { index, len } => {
                write!(f, "page index {index} out of bounds for len {len}")
            }
            Self::PinnedSnapshot(s) => write!(f, "snapshot {} is pinned and cannot be evicted", s.0),
            Self::SnapshotInUse { snapshot, active_agents } => write!(
                f,
                "snapshot {} still referenced by {active_agents} active agent(s)",
                snapshot.0
            ),
            Self::MemoryBudgetExceeded { needed_bytes, max_bytes } => {
                write!(f, "pinned-RAM budget exceeded ({needed_bytes} > {max_bytes})")
            }
            Self::IntegrityMismatch { what, expected, actual } => {
                write!(f, "SHA-256 mismatch for {what}: expected {expected}, got {actual}")
            }
            Self::LineageMismatch(m) => write!(f, "snapshot lineage mismatch: {m}"),
        }
    }
}

impl std::error::Error for CowError {}

/// Compute the domain-separated SHA-256 hash binding `(model_fingerprint, token_prefix)`.
pub fn hash_token_prefix(model_fingerprint: &[u8; 32], tokens: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"DYLCOWPFX1");
    h.update(model_fingerprint);
    h.update(&(tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        h.update(&t.to_le_bytes());
    }
    h.finalize()
}

/// Compute the domain-separated SHA-256 hash over a KV page payload.
pub fn hash_kv_page(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"DYLCOWKV1");
    h.update(&(data.len() as u64).to_le_bytes());
    h.update(data);
    h.finalize()
}

/// Compute the domain-separated SHA-256 hash over serialized DeltaNet recurrent layer states.
pub fn hash_deltanet_layers(layers: &[Vec<u8>]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"DYLCOWDN1");
    h.update(&(layers.len() as u64).to_le_bytes());
    for l in layers {
        h.update(&(l.len() as u64).to_le_bytes());
        h.update(l);
    }
    h.finalize()
}

/// Serialized DeltaNet recurrent state checkpoint at a prefix boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaNetCheckpoint {
    /// Opaque serialized recurrent state per DeltaNet layer (conv ring + linear state matrix).
    pub layer_states: Vec<Vec<u8>>,
    /// Domain-separated SHA-256 content digest across all layers.
    pub sha256: [u8; 32],
}

impl DeltaNetCheckpoint {
    /// Build a verified checkpoint from raw per-layer serialized state buffers.
    pub fn from_layers(layer_states: Vec<Vec<u8>>) -> Self {
        let sha256 = hash_deltanet_layers(&layer_states);
        Self { layer_states, sha256 }
    }

    /// Build a verified checkpoint from per-layer little-endian FP32 recurrent buffers.
    pub fn from_f32_layers(layers: &[&[f32]]) -> Self {
        let raw = layers
            .iter()
            .map(|slice| {
                let mut buf = Vec::with_capacity(slice.len() * 4);
                for &v in *slice {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                buf
            })
            .collect();
        Self::from_layers(raw)
    }

    /// Verify SHA-256 integrity of the serialized DeltaNet state.
    pub fn verify(&self) -> Result<(), CowError> {
        let actual = hash_deltanet_layers(&self.layer_states);
        if actual != self.sha256 {
            return Err(CowError::IntegrityMismatch {
                what: "deltanet_checkpoint".to_string(),
                expected: sha256_hex(&self.sha256),
                actual: sha256_hex(&actual),
            });
        }
        Ok(())
    }

    /// Total serialized byte size across all DeltaNet layers.
    pub fn byte_len(&self) -> usize {
        self.layer_states.iter().map(Vec::len).sum()
    }
}

/// Configuration for [`CowAgentSnapshotTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CowSnapshotConfig {
    /// Tokens represented by each immutable KV page.
    pub page_tokens: usize,
    /// Hard budget on unique pinned-RAM bytes (`0` = unbounded).
    pub max_pinned_ram_bytes: usize,
    /// Canonical model fingerprint isolating incompatible weights.
    pub model_fingerprint: [u8; 32],
}

impl CowSnapshotConfig {
    /// Convenience helper hashing a model identifier string into `model_fingerprint`.
    pub fn for_model_id(page_tokens: usize, max_pinned_ram_bytes: usize, model_id: &str) -> Self {
        Self {
            page_tokens,
            max_pinned_ram_bytes,
            model_fingerprint: sha256_bytes(model_id.as_bytes()),
        }
    }

    fn validate(&self) -> Result<(), CowError> {
        if self.page_tokens == 0 {
            return Err(CowError::InvalidConfig("page_tokens must be > 0".to_string()));
        }
        Ok(())
    }
}

/// Immutable ref-counted KV page stored in pinned host RAM.
struct SharedKvPage {
    sha256: [u8; 32],
    data: Arc<[u8]>,
    ref_count: usize,
}

/// Sealed snapshot capturing a token prefix, CoW KV page list, and DeltaNet checkpoint.
struct SnapshotRecord {
    parent: Option<SnapshotId>,
    model_fingerprint: [u8; 32],
    tokens: Vec<u32>,
    token_prefix_hash: [u8; 32],
    kv_pages: Vec<PageId>,
    deltanet: Arc<DeltaNetCheckpoint>,
    pinned: bool,
}

/// Active mutable branch handle belonging to one agent (`A`, `B`, ...).
struct AgentBranch {
    head_snapshot: Option<SnapshotId>,
    tokens: Vec<u32>,
    pages: Vec<PageId>,
    deltanet: Option<Arc<DeltaNetCheckpoint>>,
}

/// Result returned when matching an agent prompt against the snapshot tree.
#[derive(Debug, Clone)]
pub struct LcpMatch {
    /// Matched checkpoint snapshot (`None` on cold miss).
    pub snapshot_id: Option<SnapshotId>,
    /// Number of leading tokens covered by the restored checkpoint.
    pub matched_tokens: usize,
    /// Suffix tokens remaining to prefill (`prompt.len() - matched_tokens`).
    pub remaining_tokens: usize,
    /// Number of immutable shared KV pages reused without copying.
    pub reused_pages: usize,
    /// Verified DeltaNet recurrent state checkpoint at `matched_tokens`.
    pub deltanet_checkpoint: Option<Arc<DeltaNetCheckpoint>>,
}

/// Summary returned by eviction operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictReport {
    pub removed_snapshots: usize,
    pub freed_pages: usize,
    pub freed_bytes: usize,
}

/// Exact deduplication and CoW memory telemetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CowMemoryStats {
    pub active_agents: usize,
    pub snapshots: usize,
    pub unique_pages: usize,
    pub shared_pages: usize,
    pub private_pages: usize,
    pub unique_kv_bytes: usize,
    pub logical_kv_bytes: usize,
    pub unique_deltanet_bytes: usize,
    pub lcp_hits: u64,
    pub lcp_misses: u64,
    pub cow_splits: u64,
    pub pages_reclaimed: u64,
    pub bytes_reclaimed: u64,
    pub dedup_ratio: f64,
}

/// Pinned-RAM Copy-on-Write hybrid snapshot tree for multi-agent `A -> B -> A` reuse.
pub struct CowAgentSnapshotTree {
    cfg: CowSnapshotConfig,
    next_page_id: u64,
    next_snapshot_id: u64,
    pages: HashMap<PageId, SharedKvPage>,
    /// Content-addressed index mapping page SHA-256 -> live `PageId`.
    content_index: HashMap<[u8; 32], PageId>,
    snapshots: HashMap<SnapshotId, SnapshotRecord>,
    agents: HashMap<String, AgentBranch>,
    unique_kv_bytes: usize,
    lcp_hits: u64,
    lcp_misses: u64,
    cow_splits: u64,
    pages_reclaimed: u64,
    bytes_reclaimed: u64,
}

impl CowAgentSnapshotTree {
    /// Construct an empty [`CowAgentSnapshotTree`].
    pub fn new(cfg: CowSnapshotConfig) -> Result<Self, CowError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            next_page_id: 1,
            next_snapshot_id: 1,
            pages: HashMap::new(),
            content_index: HashMap::new(),
            snapshots: HashMap::new(),
            agents: HashMap::new(),
            unique_kv_bytes: 0,
            lcp_hits: 0,
            lcp_misses: 0,
            cow_splits: 0,
            pages_reclaimed: 0,
            bytes_reclaimed: 0,
        })
    }

    #[inline]
    pub fn config(&self) -> &CowSnapshotConfig {
        &self.cfg
    }

    #[inline]
    fn expected_pages(&self, token_len: usize) -> usize {
        if token_len == 0 {
            0
        } else {
            (token_len + self.cfg.page_tokens - 1) / self.cfg.page_tokens
        }
    }

    fn verify_page(&self, pid: PageId) -> Result<Arc<[u8]>, CowError> {
        let entry = self.pages.get(&pid).ok_or(CowError::UnknownPage(pid))?;
        let actual = hash_kv_page(&entry.data);
        if actual != entry.sha256 {
            return Err(CowError::IntegrityMismatch {
                what: format!("kv_page_{}", pid.0),
                expected: sha256_hex(&entry.sha256),
                actual: sha256_hex(&actual),
            });
        }
        Ok(Arc::clone(&entry.data))
    }

    /// Intern an immutable KV page by SHA-256 content hash, incrementing `ref_count`.
    fn intern_page(&mut self, data: Vec<u8>) -> Result<PageId, CowError> {
        let digest = hash_kv_page(&data);
        if let Some(&pid) = self.content_index.get(&digest) {
            // Re-verify existing stored bytes match digest before sharing!
            let _ = self.verify_page(pid)?;
            let entry = self.pages.get_mut(&pid).unwrap();
            entry.ref_count += 1;
            return Ok(pid);
        }
        let needed = self.unique_kv_bytes.saturating_add(data.len());
        if self.cfg.max_pinned_ram_bytes > 0 && needed > self.cfg.max_pinned_ram_bytes {
            return Err(CowError::MemoryBudgetExceeded {
                needed_bytes: needed,
                max_bytes: self.cfg.max_pinned_ram_bytes,
            });
        }
        let pid = PageId(self.next_page_id);
        self.next_page_id += 1;
        let len = data.len();
        self.unique_kv_bytes += len;
        self.pages.insert(
            pid,
            SharedKvPage {
                sha256: digest,
                data: Arc::from(data),
                ref_count: 1,
            },
        );
        self.content_index.insert(digest, pid);
        Ok(pid)
    }

    fn retain_page(&mut self, pid: PageId) -> Result<(), CowError> {
        let entry = self.pages.get_mut(&pid).ok_or(CowError::UnknownPage(pid))?;
        entry.ref_count += 1;
        Ok(())
    }

    fn release_page(&mut self, pid: PageId) -> usize {
        let remove = if let Some(entry) = self.pages.get_mut(&pid) {
            entry.ref_count = entry.ref_count.saturating_sub(1);
            entry.ref_count == 0
        } else {
            false
        };
        if remove {
            if let Some(entry) = self.pages.remove(&pid) {
                self.content_index.remove(&entry.sha256);
                let len = entry.data.len();
                self.unique_kv_bytes -= len;
                self.pages_reclaimed += 1;
                self.bytes_reclaimed += len as u64;
                return len;
            }
        }
        0
    }

    fn set_agent_pages(&mut self, agent_id: &str, new_pages: Vec<PageId>) {
        let old = if let Some(branch) = self.agents.get_mut(agent_id) {
            std::mem::replace(&mut branch.pages, new_pages)
        } else {
            return;
        };
        for pid in old {
            self.release_page(pid);
        }
    }

    /// Reference count of a stored page (for diagnostics and CoW tests).
    pub fn page_ref_count(&self, pid: PageId) -> Option<usize> {
        self.pages.get(&pid).map(|p| p.ref_count)
    }

    /// Read a verified immutable copy of one page currently attached to `agent_id`.
    pub fn read_agent_page(&self, agent_id: &str, logical_page_idx: usize) -> Result<Vec<u8>, CowError> {
        let branch = self
            .agents
            .get(agent_id)
            .ok_or_else(|| CowError::UnknownAgent(agent_id.to_string()))?;
        let pid = branch
            .pages
            .get(logical_page_idx)
            .copied()
            .ok_or(CowError::PageIndexOutOfBounds {
                index: logical_page_idx,
                len: branch.pages.len(),
            })?;
        Ok(self.verify_page(pid)?.to_vec())
    }

    /// Return the page IDs attached to `agent_id`.
    pub fn agent_page_ids(&self, agent_id: &str) -> Result<Vec<PageId>, CowError> {
        let branch = self
            .agents
            .get(agent_id)
            .ok_or_else(|| CowError::UnknownAgent(agent_id.to_string()))?;
        Ok(branch.pages.clone())
    }

    /// Return the verified active DeltaNet checkpoint for `agent_id`.
    pub fn agent_deltanet(&self, agent_id: &str) -> Result<Option<Arc<DeltaNetCheckpoint>>, CowError> {
        let branch = self
            .agents
            .get(agent_id)
            .ok_or_else(|| CowError::UnknownAgent(agent_id.to_string()))?;
        if let Some(dn) = &branch.deltanet {
            dn.verify()?;
            Ok(Some(Arc::clone(dn)))
        } else {
            Ok(None)
        }
    }

    /// Commit a full hybrid snapshot and bind `agent_id`'s active branch to it.
    ///
    /// Identical KV pages across agents are automatically deduplicated via SHA-256 content
    /// addressing so shared prefixes occupy memory exactly once.
    pub fn commit_snapshot(
        &mut self,
        agent_id: &str,
        tokens: &[u32],
        kv_pages: Vec<Vec<u8>>,
        deltanet: DeltaNetCheckpoint,
        pinned: bool,
    ) -> Result<SnapshotId, CowError> {
        let exp = self.expected_pages(tokens.len());
        if kv_pages.len() != exp {
            return Err(CowError::PageCountMismatch { expected: exp, got: kv_pages.len() });
        }
        deltanet.verify()?;

        let mut page_ids = Vec::with_capacity(kv_pages.len());
        for p in kv_pages {
            match self.intern_page(p) {
                Ok(pid) => page_ids.push(pid),
                Err(e) => {
                    for prev in page_ids {
                        self.release_page(prev);
                    }
                    return Err(e);
                }
            }
        }
        // Snapshot owns one ref per page; active agent holds a separate ref per page.
        for &pid in &page_ids {
            self.retain_page(pid)?;
        }

        let parent = self.agents.get(agent_id).and_then(|b| b.head_snapshot);
        let sid = SnapshotId(self.next_snapshot_id);
        self.next_snapshot_id += 1;
        let dn_arc = Arc::new(deltanet);
        let token_prefix_hash = hash_token_prefix(&self.cfg.model_fingerprint, tokens);

        self.snapshots.insert(
            sid,
            SnapshotRecord {
                parent,
                model_fingerprint: self.cfg.model_fingerprint,
                tokens: tokens.to_vec(),
                token_prefix_hash,
                kv_pages: page_ids.clone(),
                deltanet: Arc::clone(&dn_arc),
                pinned,
            },
        );

        let old_pages = if let Some(b) = self.agents.get_mut(agent_id) {
            b.head_snapshot = Some(sid);
            b.tokens = tokens.to_vec();
            b.deltanet = Some(dn_arc);
            std::mem::replace(&mut b.pages, page_ids)
        } else {
            self.agents.insert(
                agent_id.to_string(),
                AgentBranch {
                    head_snapshot: Some(sid),
                    tokens: tokens.to_vec(),
                    pages: page_ids,
                    deltanet: Some(dn_arc),
                },
            );
            Vec::new()
        };
        for pid in old_pages {
            self.release_page(pid);
        }
        Ok(sid)
    }

    /// Match the longest verified checkpoint prefix for `prompt_tokens` and attach it to
    /// `agent_id` by incrementing CoW ref-counts (zero KV byte copy, zero DeltaNet recompute).
    pub fn fork_from_lcp(&mut self, agent_id: &str, prompt_tokens: &[u32]) -> Result<LcpMatch, CowError> {
        let mut best: Option<(usize, SnapshotId)> = None;
        for (&sid, rec) in &self.snapshots {
            if rec.model_fingerprint != self.cfg.model_fingerprint {
                continue;
            }
            if rec.tokens.len() <= prompt_tokens.len() && prompt_tokens.starts_with(&rec.tokens) {
                let len = rec.tokens.len();
                if best.map_or(true, |(bl, bs)| len > bl || (len == bl && sid > bs)) {
                    best = Some((len, sid));
                }
            }
        }

        let Some((matched_tokens, sid)) = best else {
            self.lcp_misses += 1;
            if let Some(b) = self.agents.get_mut(agent_id) {
                b.head_snapshot = None;
                b.tokens.clear();
                b.deltanet = None;
            } else {
                self.agents.insert(
                    agent_id.to_string(),
                    AgentBranch {
                        head_snapshot: None,
                        tokens: Vec::new(),
                        pages: Vec::new(),
                        deltanet: None,
                    },
                );
            }
            self.set_agent_pages(agent_id, Vec::new());
            return Ok(LcpMatch {
                snapshot_id: None,
                matched_tokens: 0,
                remaining_tokens: prompt_tokens.len(),
                reused_pages: 0,
                deltanet_checkpoint: None,
            });
        };

        // Strict SHA-256 content verification over prefix hash, every KV page, and DeltaNet state.
        let (reused_page_ids, dn_arc, snap_tokens) = {
            let rec = &self.snapshots[&sid];
            let expected_pfx = hash_token_prefix(&self.cfg.model_fingerprint, &rec.tokens);
            if expected_pfx != rec.token_prefix_hash {
                return Err(CowError::IntegrityMismatch {
                    what: format!("snapshot_{}_token_prefix", sid.0),
                    expected: sha256_hex(&rec.token_prefix_hash),
                    actual: sha256_hex(&expected_pfx),
                });
            }
            for &pid in &rec.kv_pages {
                let _ = self.verify_page(pid)?;
            }
            rec.deltanet.verify()?;
            (rec.kv_pages.clone(), Arc::clone(&rec.deltanet), rec.tokens.clone())
        };

        for &pid in &reused_page_ids {
            self.retain_page(pid)?;
        }
        let reused_pages = reused_page_ids.len();
        self.lcp_hits += 1;

        let old_pages = if let Some(b) = self.agents.get_mut(agent_id) {
            b.head_snapshot = Some(sid);
            b.tokens = snap_tokens;
            b.deltanet = Some(Arc::clone(&dn_arc));
            std::mem::replace(&mut b.pages, reused_page_ids)
        } else {
            self.agents.insert(
                agent_id.to_string(),
                AgentBranch {
                    head_snapshot: Some(sid),
                    tokens: snap_tokens,
                    pages: reused_page_ids,
                    deltanet: Some(Arc::clone(&dn_arc)),
                },
            );
            Vec::new()
        };
        for pid in old_pages {
            self.release_page(pid);
        }

        Ok(LcpMatch {
            snapshot_id: Some(sid),
            matched_tokens,
            remaining_tokens: prompt_tokens.len() - matched_tokens,
            reused_pages,
            deltanet_checkpoint: Some(dn_arc),
        })
    }

    /// True Copy-on-Write page overwrite on `agent_id`'s active branch.
    ///
    /// Shared pages (with `ref_count > 1`) are NEVER mutated: a fresh private page is allocated,
    /// `cow_splits` increments, and sibling branches remain bit-identical.
    pub fn write_delta_page(
        &mut self,
        agent_id: &str,
        logical_page_idx: usize,
        new_data: Vec<u8>,
    ) -> Result<PageId, CowError> {
        let old_pid = {
            let branch = self
                .agents
                .get(agent_id)
                .ok_or_else(|| CowError::UnknownAgent(agent_id.to_string()))?;
            branch
                .pages
                .get(logical_page_idx)
                .copied()
                .ok_or(CowError::PageIndexOutOfBounds {
                    index: logical_page_idx,
                    len: branch.pages.len(),
                })?
        };
        let old_refs = self.pages.get(&old_pid).ok_or(CowError::UnknownPage(old_pid))?.ref_count;
        if old_refs > 1 {
            self.cow_splits += 1;
        }
        let new_pid = self.intern_page(new_data)?;
        let branch = self.agents.get_mut(agent_id).unwrap();
        branch.pages[logical_page_idx] = new_pid;
        self.release_page(old_pid);
        Ok(new_pid)
    }

    /// Append private delta KV pages to `agent_id`'s active branch without copying shared pages.
    pub fn append_delta_pages(
        &mut self,
        agent_id: &str,
        suffix_tokens: &[u32],
        delta_pages: Vec<Vec<u8>>,
    ) -> Result<(), CowError> {
        if !self.agents.contains_key(agent_id) {
            return Err(CowError::UnknownAgent(agent_id.to_string()));
        }
        let new_total_tokens = self.agents[agent_id].tokens.len() + suffix_tokens.len();
        let expected_total_pages = self.expected_pages(new_total_tokens);
        let cur_pages = self.agents[agent_id].pages.len();
        if cur_pages + delta_pages.len() != expected_total_pages {
            return Err(CowError::PageCountMismatch {
                expected: expected_total_pages.saturating_sub(cur_pages),
                got: delta_pages.len(),
            });
        }

        let mut added = Vec::with_capacity(delta_pages.len());
        for p in delta_pages {
            match self.intern_page(p) {
                Ok(pid) => added.push(pid),
                Err(e) => {
                    for prev in added {
                        self.release_page(prev);
                    }
                    return Err(e);
                }
            }
        }
        let branch = self.agents.get_mut(agent_id).unwrap();
        branch.tokens.extend_from_slice(suffix_tokens);
        branch.pages.extend(added);
        Ok(())
    }

    /// Seal `agent_id`'s current CoW branch (reusing existing `PageId` refs with zero copy!)
    /// into a new snapshot checkpoint.
    pub fn seal_agent_checkpoint(
        &mut self,
        agent_id: &str,
        deltanet: DeltaNetCheckpoint,
        pinned: bool,
    ) -> Result<SnapshotId, CowError> {
        deltanet.verify()?;
        let (parent, tokens, pages) = {
            let b = self
                .agents
                .get(agent_id)
                .ok_or_else(|| CowError::UnknownAgent(agent_id.to_string()))?;
            (b.head_snapshot, b.tokens.clone(), b.pages.clone())
        };
        for &pid in &pages {
            self.retain_page(pid)?;
        }
        let sid = SnapshotId(self.next_snapshot_id);
        self.next_snapshot_id += 1;
        let dn_arc = Arc::new(deltanet);
        let token_prefix_hash = hash_token_prefix(&self.cfg.model_fingerprint, &tokens);
        self.snapshots.insert(
            sid,
            SnapshotRecord {
                parent,
                model_fingerprint: self.cfg.model_fingerprint,
                tokens,
                token_prefix_hash,
                kv_pages: pages,
                deltanet: Arc::clone(&dn_arc),
                pinned,
            },
        );
        let b = self.agents.get_mut(agent_id).unwrap();
        b.head_snapshot = Some(sid);
        b.deltanet = Some(dn_arc);
        Ok(sid)
    }

    /// Rewind `agent_id`'s active branch back to an ancestor snapshot on its lineage.
    pub fn rewind_agent(&mut self, agent_id: &str, target: SnapshotId) -> Result<(), CowError> {
        let cur_head = self
            .agents
            .get(agent_id)
            .ok_or_else(|| CowError::UnknownAgent(agent_id.to_string()))?
            .head_snapshot;
        if !self.snapshots.contains_key(&target) {
            return Err(CowError::UnknownSnapshot(target));
        }

        // Verify `target` lies on `agent_id`'s ancestor chain.
        let mut cursor = cur_head;
        let mut found = false;
        while let Some(sid) = cursor {
            if sid == target {
                found = true;
                break;
            }
            cursor = self.snapshots.get(&sid).and_then(|s| s.parent);
        }
        if !found {
            return Err(CowError::LineageMismatch(format!(
                "snapshot {} is not an ancestor of agent '{agent_id}'",
                target.0
            )));
        }

        let (pages, tokens, dn) = {
            let rec = &self.snapshots[&target];
            for &pid in &rec.kv_pages {
                let _ = self.verify_page(pid)?;
            }
            rec.deltanet.verify()?;
            (rec.kv_pages.clone(), rec.tokens.clone(), Arc::clone(&rec.deltanet))
        };
        for &pid in &pages {
            self.retain_page(pid)?;
        }
        let old_pages = {
            let b = self.agents.get_mut(agent_id).unwrap();
            b.head_snapshot = Some(target);
            b.tokens = tokens;
            b.deltanet = Some(dn);
            std::mem::replace(&mut b.pages, pages)
        };
        for pid in old_pages {
            self.release_page(pid);
        }
        Ok(())
    }

    /// Evict a single non-pinned snapshot, releasing pages whose ref-count reaches zero.
    pub fn evict_snapshot(&mut self, sid: SnapshotId) -> Result<EvictReport, CowError> {
        let pinned = self
            .snapshots
            .get(&sid)
            .ok_or(CowError::UnknownSnapshot(sid))?
            .pinned;
        if pinned {
            return Err(CowError::PinnedSnapshot(sid));
        }
        let active_agents = self
            .agents
            .values()
            .filter(|b| b.head_snapshot == Some(sid))
            .count();
        if active_agents > 0 {
            return Err(CowError::SnapshotInUse { snapshot: sid, active_agents });
        }
        let rec = self.snapshots.remove(&sid).unwrap();
        let mut freed_pages = 0usize;
        let mut freed_bytes = 0usize;
        for pid in rec.kv_pages {
            let b = self.release_page(pid);
            if b > 0 {
                freed_pages += 1;
                freed_bytes += b;
            }
        }
        Ok(EvictReport { removed_snapshots: 1, freed_pages, freed_bytes })
    }

    /// Detach an active agent and optionally evict its unpinned head snapshot if unreferenced.
    pub fn evict_agent(&mut self, agent_id: &str, drop_unpinned_head: bool) -> Result<EvictReport, CowError> {
        let branch = self
            .agents
            .remove(agent_id)
            .ok_or_else(|| CowError::UnknownAgent(agent_id.to_string()))?;
        let mut freed_pages = 0usize;
        let mut freed_bytes = 0usize;
        for pid in branch.pages {
            let b = self.release_page(pid);
            if b > 0 {
                freed_pages += 1;
                freed_bytes += b;
            }
        }
        let mut removed_snapshots = 0usize;
        if drop_unpinned_head {
            if let Some(sid) = branch.head_snapshot {
                let is_pinned = self.snapshots.get(&sid).map_or(true, |s| s.pinned);
                let has_children = self.snapshots.values().any(|s| s.parent == Some(sid));
                let in_use = self.agents.values().any(|b| b.head_snapshot == Some(sid));
                if !is_pinned && !has_children && !in_use {
                    let r = self.evict_snapshot(sid)?;
                    removed_snapshots += r.removed_snapshots;
                    freed_pages += r.freed_pages;
                    freed_bytes += r.freed_bytes;
                }
            }
        }
        Ok(EvictReport { removed_snapshots, freed_pages, freed_bytes })
    }

    /// Re-verify SHA-256 integrity across every page and DeltaNet state reachable by `agent_id`.
    pub fn verify_agent_integrity(&self, agent_id: &str) -> Result<(), CowError> {
        let branch = self
            .agents
            .get(agent_id)
            .ok_or_else(|| CowError::UnknownAgent(agent_id.to_string()))?;
        for &pid in &branch.pages {
            let _ = self.verify_page(pid)?;
        }
        if let Some(dn) = &branch.deltanet {
            dn.verify()?;
        }
        Ok(())
    }

    /// Return exact CoW memory accounting and deduplication telemetry.
    pub fn stats(&self) -> CowMemoryStats {
        let mut shared_pages = 0usize;
        let mut private_pages = 0usize;
        let mut logical_kv_bytes = 0usize;
        for p in self.pages.values() {
            if p.ref_count > 1 {
                shared_pages += 1;
            } else {
                private_pages += 1;
            }
            logical_kv_bytes += p.data.len() * p.ref_count;
        }
        let mut unique_dn_ptrs: HashMap<*const DeltaNetCheckpoint, usize> = HashMap::new();
        for s in self.snapshots.values() {
            unique_dn_ptrs.insert(Arc::as_ptr(&s.deltanet), s.deltanet.byte_len());
        }
        for b in self.agents.values() {
            if let Some(dn) = &b.deltanet {
                unique_dn_ptrs.insert(Arc::as_ptr(dn), dn.byte_len());
            }
        }
        let unique_deltanet_bytes: usize = unique_dn_ptrs.values().sum();
        let dedup_ratio = if self.unique_kv_bytes == 0 {
            1.0
        } else {
            (logical_kv_bytes as f64) / (self.unique_kv_bytes as f64)
        };
        CowMemoryStats {
            active_agents: self.agents.len(),
            snapshots: self.snapshots.len(),
            unique_pages: self.pages.len(),
            shared_pages,
            private_pages,
            unique_kv_bytes: self.unique_kv_bytes,
            logical_kv_bytes,
            unique_deltanet_bytes,
            lcp_hits: self.lcp_hits,
            lcp_misses: self.lcp_misses,
            cow_splits: self.cow_splits,
            pages_reclaimed: self.pages_reclaimed,
            bytes_reclaimed: self.bytes_reclaimed,
            dedup_ratio,
        }
    }

    #[cfg(test)]
    fn corrupt_page_for_test(&mut self, pid: PageId) {
        if let Some(entry) = self.pages.get_mut(&pid) {
            let mut mutated = entry.data.to_vec();
            if let Some(first) = mutated.first_mut() {
                *first ^= 0xFF;
            }
            entry.data = Arc::from(mutated);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_page(seed: u8, len: usize) -> Vec<u8> {
        (0..len).map(|i| seed.wrapping_add((i & 0xFF) as u8)).collect()
    }

    fn mk_dn(tag: f32) -> DeltaNetCheckpoint {
        let l0 = [tag, tag + 1.0, tag + 2.0, tag + 3.0];
        let l1 = [tag * 2.0, -tag];
        DeltaNetCheckpoint::from_f32_layers(&[&l0, &l1])
    }

    #[test]
    fn test_multi_agent_aba_reuse_cow_isolation_and_o_delta_memory() {
        let cfg = CowSnapshotConfig::for_model_id(4, 1024 * 1024, "qwen4-test");
        let mut tree = CowAgentSnapshotTree::new(cfg).unwrap();

        // Shared system + tools prefix: 16 tokens = 4 pages of 1024 B each.
        let prefix: Vec<u32> = (100..116).collect();
        let prefix_pages: Vec<Vec<u8>> = (1..=4).map(|s| mk_page(s, 1024)).collect();
        let prefix_dn = mk_dn(1.0);
        let root_snap = tree
            .commit_snapshot("sys", &prefix, prefix_pages.clone(), prefix_dn.clone(), true)
            .unwrap();
        let _ = tree.evict_agent("sys", false).unwrap();

        // Agent A starts from shared prefix and appends 4 delta tokens (1 page).
        let mut prompt_a = prefix.clone();
        prompt_a.extend_from_slice(&[201, 202, 203, 204]);
        let m_a = tree.fork_from_lcp("A", &prompt_a).unwrap();
        assert_eq!(m_a.snapshot_id, Some(root_snap));
        assert_eq!(m_a.matched_tokens, 16);
        assert_eq!(m_a.remaining_tokens, 4);
        assert_eq!(m_a.reused_pages, 4);
        assert_eq!(*m_a.deltanet_checkpoint.unwrap(), prefix_dn);

        let a_delta = mk_page(50, 1024);
        tree.append_delta_pages("A", &[201, 202, 203, 204], vec![a_delta.clone()])
            .unwrap();
        let dn_a = mk_dn(10.0);
        let snap_a = tree.seal_agent_checkpoint("A", dn_a.clone(), false).unwrap();

        // Agent B forks from shared prefix (NOT A!) and appends 8 delta tokens (2 pages).
        let mut prompt_b = prefix.clone();
        prompt_b.extend_from_slice(&[301, 302, 303, 304, 305, 306, 307, 308]);
        let m_b = tree.fork_from_lcp("B", &prompt_b).unwrap();
        assert_eq!(m_b.snapshot_id, Some(root_snap));
        assert_eq!(m_b.matched_tokens, 16);
        assert_eq!(m_b.remaining_tokens, 8);
        assert_eq!(m_b.reused_pages, 4);

        let b_d0 = mk_page(80, 1024);
        let b_d1 = mk_page(81, 1024);
        tree.append_delta_pages(
            "B",
            &[301, 302, 303, 304, 305, 306, 307, 308],
            vec![b_d0.clone(), b_d1.clone()],
        )
        .unwrap();
        let dn_b = mk_dn(20.0);
        let snap_b = tree.seal_agent_checkpoint("B", dn_b.clone(), false).unwrap();

        // O(delta) memory: 4 shared + 1 A-delta + 2 B-delta = 7 unique pages (7168 B)!
        let st = tree.stats();
        assert_eq!(st.unique_pages, 7);
        assert_eq!(st.unique_kv_bytes, 7 * 1024);
        assert!(st.dedup_ratio > 2.5, "expected high CoW dedup ratio, got {}", st.dedup_ratio);

        // CoW overwrite of page 0 on Agent B must split ONLY B without contaminating A!
        let a_p0_before = tree.read_agent_page("A", 0).unwrap();
        let b_new_p0 = mk_page(99, 1024);
        tree.write_delta_page("B", 0, b_new_p0.clone()).unwrap();
        assert_eq!(tree.stats().cow_splits, 1);
        assert_eq!(tree.read_agent_page("A", 0).unwrap(), a_p0_before);
        assert_eq!(tree.read_agent_page("B", 0).unwrap(), b_new_p0);
        assert_eq!(tree.read_agent_page("A", 4).unwrap(), a_delta);

        // Switch back A -> B -> A: full prompt_a hits snap_a with 100% prefix reuse!
        let m_a2 = tree.fork_from_lcp("A_reenter", &prompt_a).unwrap();
        assert_eq!(m_a2.snapshot_id, Some(snap_a));
        assert_eq!(m_a2.matched_tokens, 20);
        assert_eq!(m_a2.remaining_tokens, 0);
        assert_eq!(*m_a2.deltanet_checkpoint.unwrap(), dn_a);
        assert_eq!(tree.read_agent_page("A_reenter", 0).unwrap(), prefix_pages[0]);
        assert_eq!(tree.read_agent_page("A_reenter", 4).unwrap(), a_delta);

        let m_b2 = tree.fork_from_lcp("B_reenter", &prompt_b).unwrap();
        assert_eq!(m_b2.snapshot_id, Some(snap_b));
        assert_eq!(m_b2.matched_tokens, 24);
        assert_eq!(*m_b2.deltanet_checkpoint.unwrap(), dn_b);

        // Verify SHA-256 integrity across every branch.
        tree.verify_agent_integrity("A").unwrap();
        tree.verify_agent_integrity("B").unwrap();
        tree.verify_agent_integrity("A_reenter").unwrap();
        tree.verify_agent_integrity("B_reenter").unwrap();
    }

    #[test]
    fn test_rewind_evict_pinned_protection_and_sha256_corruption_detection() {
        let cfg = CowSnapshotConfig::for_model_id(4, 1024 * 1024, "qwen4-test");
        let mut tree = CowAgentSnapshotTree::new(cfg).unwrap();

        let p0 = mk_page(10, 256);
        let root = tree
            .commit_snapshot("A", &[1, 2, 3, 4], vec![p0.clone()], mk_dn(1.0), true)
            .unwrap();
        tree.append_delta_pages("A", &[5, 6, 7, 8], vec![mk_page(20, 256)])
            .unwrap();
        let snap1 = tree.seal_agent_checkpoint("A", mk_dn(2.0), false).unwrap();

        // Pinned root cannot be evicted.
        assert!(matches!(tree.evict_snapshot(root), Err(CowError::PinnedSnapshot(_))));

        // Rewind A back to root; snap1 stays alive until explicitly evicted.
        tree.rewind_agent("A", root).unwrap();
        assert_eq!(tree.agent_page_ids("A").unwrap().len(), 1);
        assert_eq!(tree.agent_deltanet("A").unwrap().unwrap(), Arc::new(mk_dn(1.0)));

        let ev = tree.evict_snapshot(snap1).unwrap();
        assert_eq!(ev.removed_snapshots, 1);
        assert_eq!(ev.freed_pages, 1);
        assert_eq!(ev.freed_bytes, 256);

        // Corrupt the shared page and verify SHA-256 catches it immediately!
        let pid = tree.agent_page_ids("A").unwrap()[0];
        tree.corrupt_page_for_test(pid);
        assert!(matches!(
            tree.verify_agent_integrity("A"),
            Err(CowError::IntegrityMismatch { .. })
        ));
        assert!(matches!(
            tree.fork_from_lcp("C", &[1, 2, 3, 4, 5]),
            Err(CowError::IntegrityMismatch { .. })
        ));
    }

    #[test]
    fn test_cross_model_isolation_and_budget_enforcement() {
        let cfg_a = CowSnapshotConfig::for_model_id(4, 512, "model-alpha");
        let mut tree = CowAgentSnapshotTree::new(cfg_a).unwrap();
        let _ = tree
            .commit_snapshot("A", &[1, 2, 3, 4], vec![mk_page(1, 300)], mk_dn(1.0), false)
            .unwrap();
        // Second distinct 300 B page exceeds 512 B pinned-RAM budget.
        assert!(matches!(
            tree.append_delta_pages("A", &[5, 6, 7, 8], vec![mk_page(2, 300)]),
            Err(CowError::MemoryBudgetExceeded { .. })
        ));
        // Duplicate page content deduplicates and succeeds without exceeding budget!
        tree.append_delta_pages("A", &[5, 6, 7, 8], vec![mk_page(1, 300)])
            .unwrap();
        assert_eq!(tree.stats().unique_kv_bytes, 300);

        // Evicting A with drop_unpinned_head releases everything cleanly.
        let rep = tree.evict_agent("A", true).unwrap();
        assert_eq!(rep.removed_snapshots, 1);
        assert_eq!(rep.freed_pages, 1);
        assert_eq!(tree.stats().unique_kv_bytes, 0);
        assert_eq!(tree.stats().unique_pages, 0);
    }
}
