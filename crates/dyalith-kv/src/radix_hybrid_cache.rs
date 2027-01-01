//! Copy-on-Write Checkpointed Hybrid Prefix Cache (`HybridRadixCache`).
//!
//! ## Scientific Lineage
//! - **A. P. Ershov** (*Programming Program for the BESM Computer*, Moscow, 1958) &
//!   **V. M. Glushkov** (*Sintez tsifrovykh avtomatov*, Moscow, 1962) — finite-state prefix
//!   automata and exact structural state transition invariants.
//! - **L. V. Kantorovich** (Leningrad State University, 1939; *Uspekhi Mat. Nauk*, 1948) —
//!   optimal resource allocation under hard memory budgets (`max_bytes` eviction & compaction).
//! - **SGLang URC / RadixAttention** (2024–2026) and **Strata** copy-on-write hybrid prefix
//!   caching — unified radix tree for hybrid recurrent + full-attention models (Gated DeltaNet +
//!   Full GQA) using `Arc`-shared recurrent state snapshots and paged KV block references.
//!   See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.
//!
//! ## Design Rules
//! - **Pinned roots**: System prompt and tool-schema checkpoints marked `pinned = true` (or
//!   `CheckpointKind::PinnedRoot`) are never evicted by LRU or removed by compaction.
//! - **Exact restorable prefix matching**: `match_longest_restorable(tokens)` returns the deepest
//!   matched prefix that holds a valid recurrent DeltaNet snapshot and KV block references.
//!   Even if raw token KV nodes extend further, the method stops at the deepest node with a
//!   restorable recurrent state and reports the exact `delta_tokens` left to prefill.
//! - **Zero double-counting**: Memory accounting tracks unique `Arc` allocation pointers for both
//!   `DeltaNetStateSnapshot` and `KvBlockHandle`. Shared copy-on-write blocks count once.
//! - **Allocation-aware LRU eviction**: Under `max_bytes`, eviction selects the oldest non-pinned
//!   checkpoint that immediately reclaims unique bytes, and falls back to the oldest non-pinned
//!   alias if every remaining non-pinned checkpoint is wholly shared.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Stable node identifier inside [`HybridRadixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub usize);

impl NodeId {
    /// Identifier of the immutable root node (`depth_tokens == 0`).
    pub const ROOT: Self = Self(0);
}

/// Reason a hybrid checkpoint was captured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointKind {
    /// Pinned root prefix (for example system prompt + tool definitions).
    PinnedRoot,
    /// Periodic checkpoint captured every `checkpoint_interval` tokens.
    Periodic,
    /// Snapshot captured at the end of a conversation turn.
    TurnEnd,
    /// Caller-requested manual checkpoint (for example rollback anchor).
    Manual,
}

/// Recurrent state snapshot for one Gated DeltaNet layer.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetLayerSnapshot {
    /// Depthwise causal conv1d ring/state (`(conv_kernel - 1) * qkv_dim` elements).
    pub conv_state: Vec<f32>,
    /// Linear recurrent matrix state (`[h_v, d_v, d_k]` flattened).
    pub ssm_state: Vec<f32>,
}

impl DeltaNetLayerSnapshot {
    /// Construct a snapshot for one DeltaNet layer.
    pub fn new(conv_state: Vec<f32>, ssm_state: Vec<f32>) -> Self {
        Self { conv_state, ssm_state }
    }

    /// Exact payload size in bytes (`f32` elements × 4).
    #[inline]
    pub fn byte_len(&self) -> usize {
        (self.conv_state.len() + self.ssm_state.len()) * std::mem::size_of::<f32>()
    }
}

/// Copy-on-write snapshot covering all DeltaNet layers at a token boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetStateSnapshot {
    pub layers: Vec<DeltaNetLayerSnapshot>,
}

impl DeltaNetStateSnapshot {
    /// Build a multi-layer DeltaNet snapshot from per-layer state buffers.
    pub fn new(layers: Vec<DeltaNetLayerSnapshot>) -> Self {
        Self { layers }
    }

    /// Build a deterministic zero-filled snapshot (useful for preallocation and tests).
    pub fn zeroed(num_layers: usize, conv_elems: usize, ssm_elems: usize) -> Self {
        let layers = (0..num_layers)
            .map(|_| DeltaNetLayerSnapshot {
                conv_state: vec![0.0; conv_elems],
                ssm_state: vec![0.0; ssm_elems],
            })
            .collect();
        Self { layers }
    }

    /// Exact payload size in bytes across all DeltaNet layers.
    pub fn byte_len(&self) -> usize {
        self.layers.iter().map(DeltaNetLayerSnapshot::byte_len).sum()
    }
}

/// Immutable handle to one physical paged KV block shared across branches via `Arc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvBlockHandle {
    pub block_id: u64,
    pub token_count: usize,
    pub bytes: usize,
}

impl KvBlockHandle {
    pub fn new(block_id: u64, token_count: usize, bytes: usize) -> Self {
        Self { block_id, token_count, bytes }
    }
}

/// Copy-on-write ordered list of shared KV block handles for Full GQA layers.
#[derive(Debug, Clone, Default)]
pub struct KvBlockRefs {
    pub blocks: Vec<Arc<KvBlockHandle>>,
}

impl KvBlockRefs {
    pub fn new(blocks: Vec<Arc<KvBlockHandle>>) -> Self {
        Self { blocks }
    }

    /// Extend a shared prefix with newly allocated tail blocks without copying parent payloads.
    pub fn cow_extend(&self, extra_blocks: impl IntoIterator<Item = Arc<KvBlockHandle>>) -> Self {
        let mut out = self.blocks.clone();
        out.extend(extra_blocks);
        Self { blocks: out }
    }

    /// Number of referenced blocks.
    #[inline]
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// True if no KV blocks are attached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Total logical bytes if every referenced block were counted independently.
    pub fn logical_bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.bytes).sum()
    }

    /// Total tokens covered by the referenced KV blocks.
    pub fn total_tokens(&self) -> usize {
        self.blocks.iter().map(|b| b.token_count).sum()
    }
}

/// Checkpointed hybrid state stored at a radix tree node endpoint.
#[derive(Debug, Clone)]
pub struct HybridCheckpoint {
    pub token_len: usize,
    pub kind: CheckpointKind,
    pub pinned: bool,
    pub deltanet_state: Arc<DeltaNetStateSnapshot>,
    pub kv_blocks: KvBlockRefs,
    pub last_access_tick: u64,
}

impl HybridCheckpoint {
    pub fn new(
        token_len: usize,
        kind: CheckpointKind,
        pinned: bool,
        deltanet_state: Arc<DeltaNetStateSnapshot>,
        kv_blocks: KvBlockRefs,
    ) -> Self {
        let effective_pin = pinned || kind == CheckpointKind::PinnedRoot;
        Self {
            token_len,
            kind,
            pinned: effective_pin,
            deltanet_state,
            kv_blocks,
            last_access_tick: 0,
        }
    }

    #[inline]
    pub fn is_pinned(&self) -> bool {
        self.pinned || self.kind == CheckpointKind::PinnedRoot
    }

    /// Logical payload bytes referenced by this checkpoint (ignores sharing across nodes).
    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.deltanet_state.byte_len() + self.kv_blocks.logical_bytes()
    }
}

/// Configuration for [`HybridRadixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridRadixConfig {
    /// Hard budget over unique `Arc`-shared bytes (`0` disables automatic eviction).
    pub max_bytes: usize,
    /// Capture periodic checkpoints every N tokens (`0` disables periodic policy triggers).
    pub checkpoint_interval: usize,
    /// Default per-branch non-pinned checkpoint cap for [`HybridRadixCache::compact_checkpoints`].
    pub max_checkpoints_per_branch: usize,
}

impl Default for HybridRadixConfig {
    fn default() -> Self {
        Self {
            max_bytes: 512 * 1024 * 1024,
            checkpoint_interval: 512,
            max_checkpoints_per_branch: 4,
        }
    }
}

impl HybridRadixConfig {
    /// Decide whether a new checkpoint should be taken at `cur_len` tokens.
    pub fn should_checkpoint(
        &self,
        prev_checkpoint_len: usize,
        cur_len: usize,
        is_turn_end: bool,
    ) -> Option<CheckpointKind> {
        if is_turn_end && cur_len > prev_checkpoint_len {
            return Some(CheckpointKind::TurnEnd);
        }
        if self.checkpoint_interval > 0
            && cur_len >= prev_checkpoint_len.saturating_add(self.checkpoint_interval)
        {
            return Some(CheckpointKind::Periodic);
        }
        None
    }
}

/// Result returned by [`HybridRadixCache::match_longest_restorable`].
#[derive(Debug, Clone)]
pub struct RestorableMatch {
    /// Deepest tree node that carries a valid restorable checkpoint (`NodeId::ROOT` on miss).
    pub matched_node: NodeId,
    /// Prefix length covered by `checkpoint` (`0` if full prefill is required).
    pub restored_tokens: usize,
    /// Number of suffix tokens that must be prefilled (`tokens.len() - restored_tokens`).
    pub delta_tokens: usize,
    /// Longest token prefix matched in the radix tree (may exceed `restored_tokens`).
    pub longest_radix_tokens: usize,
    /// Cloned copy-on-write handles for the restored checkpoint, if any.
    pub checkpoint: Option<HybridCheckpoint>,
    /// True when no restorable checkpoint matched (`restored_tokens == 0`).
    pub requires_full_prefill: bool,
}

/// Cache telemetry snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridRadixStats {
    pub live_nodes: usize,
    pub checkpoints: usize,
    pub pinned_checkpoints: usize,
    pub unique_bytes: usize,
    pub logical_bytes: usize,
    pub evictions: u64,
    pub compactions: u64,
    pub hits: u64,
    pub misses: u64,
}

struct RadixNode {
    parent: Option<NodeId>,
    edge_tokens: Vec<u32>,
    depth_tokens: usize,
    children: HashMap<u32, NodeId>,
    checkpoint: Option<HybridCheckpoint>,
    last_access_tick: u64,
}

/// Unified token-keyed radix tree for hybrid DeltaNet + Full GQA prefix reuse.
pub struct HybridRadixCache {
    cfg: HybridRadixConfig,
    nodes: Vec<Option<RadixNode>>,
    free_list: Vec<usize>,
    tick: u64,
    evictions: u64,
    compactions: u64,
    hits: u64,
    misses: u64,
}

impl HybridRadixCache {
    /// Create a new empty radix cache with the given policy configuration.
    pub fn new(cfg: HybridRadixConfig) -> Self {
        let root = RadixNode {
            parent: None,
            edge_tokens: Vec::new(),
            depth_tokens: 0,
            children: HashMap::new(),
            checkpoint: None,
            last_access_tick: 0,
        };
        Self {
            cfg,
            nodes: vec![Some(root)],
            free_list: Vec::new(),
            tick: 0,
            evictions: 0,
            compactions: 0,
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    pub fn config(&self) -> &HybridRadixConfig {
        &self.cfg
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn alloc_node(&mut self, node: RadixNode) -> NodeId {
        if let Some(idx) = self.free_list.pop() {
            self.nodes[idx] = Some(node);
            NodeId(idx)
        } else {
            let idx = self.nodes.len();
            self.nodes.push(Some(node));
            NodeId(idx)
        }
    }

    fn node(&self, id: NodeId) -> &RadixNode {
        self.nodes[id.0].as_ref().expect("live radix node")
    }

    fn node_mut(&mut self, id: NodeId) -> &mut RadixNode {
        self.nodes[id.0].as_mut().expect("live radix node")
    }

    fn ensure_path(&mut self, tokens: &[u32], tick: u64) -> NodeId {
        let mut cur = NodeId::ROOT;
        let mut pos = 0usize;
        self.node_mut(cur).last_access_tick = tick;

        while pos < tokens.len() {
            let first = tokens[pos];
            let child_opt = self.node(cur).children.get(&first).copied();
            let Some(child_id) = child_opt else {
                let tail = tokens[pos..].to_vec();
                let new_id = self.alloc_node(RadixNode {
                    parent: Some(cur),
                    edge_tokens: tail,
                    depth_tokens: tokens.len(),
                    children: HashMap::new(),
                    checkpoint: None,
                    last_access_tick: tick,
                });
                self.node_mut(cur).children.insert(first, new_id);
                return new_id;
            };

            let (common, edge_len, child_depth) = {
                let child = self.node(child_id);
                let limit = child.edge_tokens.len().min(tokens.len() - pos);
                let mut k = 0usize;
                while k < limit && child.edge_tokens[k] == tokens[pos + k] {
                    k += 1;
                }
                (k, child.edge_tokens.len(), child.depth_tokens)
            };
            debug_assert!(common > 0);

            if common == edge_len {
                self.node_mut(child_id).last_access_tick = tick;
                cur = child_id;
                pos += common;
                continue;
            }

            // Split child edge at `common`.
            let (mid_edge, suffix_edge, old_child_tick) = {
                let child = self.node_mut(child_id);
                let suffix = child.edge_tokens.split_off(common);
                let prefix = std::mem::take(&mut child.edge_tokens);
                child.edge_tokens = suffix;
                (prefix, child.edge_tokens[0], child.last_access_tick)
            };

            let mid_depth = pos + common;
            debug_assert!(mid_depth < child_depth);
            let mid_id = self.alloc_node(RadixNode {
                parent: Some(cur),
                edge_tokens: mid_edge,
                depth_tokens: mid_depth,
                children: HashMap::new(),
                checkpoint: None,
                last_access_tick: tick.max(old_child_tick),
            });

            self.node_mut(cur).children.insert(first, mid_id);
            self.node_mut(child_id).parent = Some(mid_id);
            self.node_mut(mid_id).children.insert(suffix_edge, child_id);

            pos += common;
            cur = mid_id;
        }
        cur
    }

    /// Insert an uncheckpointed token path (for example KV-only extension ahead of the last snapshot).
    pub fn insert_tokens(&mut self, tokens: &[u32]) -> NodeId {
        let tick = self.next_tick();
        self.ensure_path(tokens, tick)
    }

    /// Insert or replace a hybrid checkpoint at `tokens`.
    ///
    /// Automatically enforces `config.max_bytes` via allocation-aware LRU eviction unless the new
    /// checkpoint itself is pinned and exceeds the budget alone.
    pub fn insert_checkpoint(&mut self, tokens: &[u32], mut checkpoint: HybridCheckpoint) -> NodeId {
        let tick = self.next_tick();
        checkpoint.token_len = tokens.len();
        checkpoint.last_access_tick = tick;
        if checkpoint.kind == CheckpointKind::PinnedRoot {
            checkpoint.pinned = true;
        }
        let node_id = self.ensure_path(tokens, tick);
        self.node_mut(node_id).checkpoint = Some(checkpoint);
        self.node_mut(node_id).last_access_tick = tick;
        if self.cfg.max_bytes > 0 {
            self.evict_to_budget(self.cfg.max_bytes);
        }
        node_id
    }

    /// Convenience helper for inserting a pinned root checkpoint (system prompt + tools).
    pub fn pin_root(
        &mut self,
        tokens: &[u32],
        deltanet_state: Arc<DeltaNetStateSnapshot>,
        kv_blocks: KvBlockRefs,
    ) -> NodeId {
        let cp = HybridCheckpoint::new(
            tokens.len(),
            CheckpointKind::PinnedRoot,
            true,
            deltanet_state,
            kv_blocks,
        );
        self.insert_checkpoint(tokens, cp)
    }

    /// Pin or unpin an existing checkpoint at `node_id`. Returns `false` if the node has none.
    pub fn set_pinned(&mut self, node_id: NodeId, pinned: bool) -> bool {
        if let Some(Some(node)) = self.nodes.get_mut(node_id.0) {
            if let Some(cp) = node.checkpoint.as_mut() {
                cp.pinned = pinned;
                if pinned {
                    cp.kind = CheckpointKind::PinnedRoot;
                } else if cp.kind == CheckpointKind::PinnedRoot {
                    cp.kind = CheckpointKind::Manual;
                }
                return true;
            }
        }
        false
    }

    /// Find the longest prefix of `tokens` that holds a valid restorable recurrent checkpoint.
    ///
    /// Updates LRU timestamps along the matched path so shared active roots stay warm.
    pub fn match_longest_restorable(&mut self, tokens: &[u32]) -> RestorableMatch {
        let tick = self.next_tick();
        let mut cur = NodeId::ROOT;
        let mut pos = 0usize;
        let mut best_node = NodeId::ROOT;
        let mut best_len = 0usize;
        let mut longest_radix = 0usize;
        let mut visited = vec![NodeId::ROOT];

        self.node_mut(cur).last_access_tick = tick;
        if self.node(cur).checkpoint.is_some() {
            best_node = cur;
            best_len = 0;
        }

        while pos < tokens.len() {
            let first = tokens[pos];
            let Some(child_id) = self.node(cur).children.get(&first).copied() else {
                break;
            };
            let (common, edge_len) = {
                let child = self.node(child_id);
                let limit = child.edge_tokens.len().min(tokens.len() - pos);
                let mut k = 0usize;
                while k < limit && child.edge_tokens[k] == tokens[pos + k] {
                    k += 1;
                }
                (k, child.edge_tokens.len())
            };
            longest_radix += common;
            if common < edge_len {
                break;
            }
            pos += common;
            cur = child_id;
            visited.push(cur);
            if self.node(cur).checkpoint.is_some() {
                best_node = cur;
                best_len = pos;
            }
        }

        for nid in visited {
            self.node_mut(nid).last_access_tick = tick;
        }

        let checkpoint = if let Some(cp) = self.node_mut(best_node).checkpoint.as_mut() {
            cp.last_access_tick = tick;
            Some(cp.clone())
        } else {
            None
        };

        if checkpoint.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }

        RestorableMatch {
            matched_node: best_node,
            restored_tokens: if checkpoint.is_some() { best_len } else { 0 },
            delta_tokens: tokens.len().saturating_sub(if checkpoint.is_some() {
                best_len
            } else {
                0
            }),
            longest_radix_tokens: longest_radix,
            requires_full_prefill: checkpoint.is_none(),
            checkpoint,
        }
    }

    /// Reconstruct the exact token sequence from `ROOT` to `node_id` (used for diagnostics/tests).
    pub fn tokens_at(&self, node_id: NodeId) -> Vec<u32> {
        let mut parts: Vec<&[u32]> = Vec::new();
        let mut cur = Some(node_id);
        while let Some(nid) = cur {
            let n = self.node(nid);
            if !n.edge_tokens.is_empty() {
                parts.push(&n.edge_tokens);
            }
            cur = n.parent;
        }
        parts.reverse();
        let total: usize = parts.iter().map(|s| s.len()).sum();
        let mut out = Vec::with_capacity(total);
        for p in parts {
            out.extend_from_slice(p);
        }
        out
    }

    /// Unique payload bytes across all live checkpoints, counting each `Arc` allocation once.
    pub fn unique_allocated_bytes(&self) -> usize {
        let mut seen_dn: HashSet<usize> = HashSet::new();
        let mut seen_kv: HashSet<usize> = HashSet::new();
        let mut total = 0usize;

        for slot in &self.nodes {
            let Some(node) = slot.as_ref() else { continue };
            let Some(cp) = node.checkpoint.as_ref() else { continue };
            let dn_ptr = Arc::as_ptr(&cp.deltanet_state) as usize;
            if seen_dn.insert(dn_ptr) {
                total += cp.deltanet_state.byte_len();
            }
            for blk in &cp.kv_blocks.blocks {
                let kv_ptr = Arc::as_ptr(blk) as usize;
                if seen_kv.insert(kv_ptr) {
                    total += blk.bytes;
                }
            }
        }
        total
    }

    /// Sum of logical bytes over all checkpoints (double-counts shared `Arc` allocations).
    pub fn logical_referenced_bytes(&self) -> usize {
        self.nodes
            .iter()
            .filter_map(|s| s.as_ref())
            .filter_map(|n| n.checkpoint.as_ref())
            .map(HybridCheckpoint::logical_bytes)
            .sum()
    }

    /// Count cache-internal references to every `Arc` allocation for allocation-aware eviction.
    fn build_ref_counts(&self) -> (HashMap<usize, usize>, HashMap<usize, usize>) {
        let mut dn_counts: HashMap<usize, usize> = HashMap::new();
        let mut kv_counts: HashMap<usize, usize> = HashMap::new();
        for slot in &self.nodes {
            let Some(node) = slot.as_ref() else { continue };
            let Some(cp) = node.checkpoint.as_ref() else { continue };
            *dn_counts.entry(Arc::as_ptr(&cp.deltanet_state) as usize).or_insert(0) += 1;
            let mut local_kv: HashSet<usize> = HashSet::new();
            for blk in &cp.kv_blocks.blocks {
                if local_kv.insert(Arc::as_ptr(blk) as usize) {
                    *kv_counts.entry(Arc::as_ptr(blk) as usize).or_insert(0) += 1;
                }
            }
        }
        (dn_counts, kv_counts)
    }

    fn reclaimable_bytes_for(
        cp: &HybridCheckpoint,
        dn_counts: &HashMap<usize, usize>,
        kv_counts: &HashMap<usize, usize>,
    ) -> usize {
        let mut gain = 0usize;
        let dn_ptr = Arc::as_ptr(&cp.deltanet_state) as usize;
        if dn_counts.get(&dn_ptr).copied() == Some(1) {
            gain += cp.deltanet_state.byte_len();
        }
        let mut local_kv: HashSet<usize> = HashSet::new();
        for blk in &cp.kv_blocks.blocks {
            let kv_ptr = Arc::as_ptr(blk) as usize;
            if local_kv.insert(kv_ptr) && kv_counts.get(&kv_ptr).copied() == Some(1) {
                gain += blk.bytes;
            }
        }
        gain
    }

    /// Evict non-pinned checkpoints using allocation-aware LRU until unique bytes `<= max_bytes`.
    ///
    /// Never evicts `pinned` root checkpoints. Returns the number of evicted checkpoints.
    pub fn evict_to_budget(&mut self, max_bytes: usize) -> usize {
        let mut evicted = 0usize;
        while self.unique_allocated_bytes() > max_bytes {
            let (dn_counts, kv_counts) = self.build_ref_counts();
            let mut best_reclaiming: Option<(u64, usize, NodeId)> = None;
            let mut best_alias: Option<(u64, NodeId)> = None;

            for (idx, slot) in self.nodes.iter().enumerate() {
                let Some(node) = slot.as_ref() else { continue };
                let Some(cp) = node.checkpoint.as_ref() else { continue };
                if cp.is_pinned() {
                    continue;
                }
                let nid = NodeId(idx);
                let gain = Self::reclaimable_bytes_for(cp, &dn_counts, &kv_counts);
                if gain > 0 {
                    let cand = (cp.last_access_tick, usize::MAX - gain, nid);
                    if best_reclaiming.is_none_or(|cur| cand < cur) {
                        best_reclaiming = Some(cand);
                    }
                } else {
                    let cand = (cp.last_access_tick, nid);
                    if best_alias.is_none_or(|cur| cand < cur) {
                        best_alias = Some(cand);
                    }
                }
            }

            let target = best_reclaiming
                .map(|(_, _, nid)| nid)
                .or_else(|| best_alias.map(|(_, nid)| nid));
            let Some(victim) = target else {
                break; // Only pinned checkpoints remain.
            };

            self.node_mut(victim).checkpoint = None;
            self.evictions += 1;
            evicted += 1;
            self.prune_and_compress_from(victim);
        }
        evicted
    }

    /// Drop redundant non-pinned checkpoints so each root-to-leaf branch retains at most
    /// `max_per_branch` unpinned checkpoints (always keeping pinned roots and preferring
    /// `TurnEnd` / most recently accessed snapshots).
    pub fn compact_checkpoints(&mut self, max_per_branch: usize) -> usize {
        let leaves: Vec<NodeId> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                let node = slot.as_ref()?;
                if node.children.is_empty() && idx != 0 {
                    Some(NodeId(idx))
                } else {
                    None
                }
            })
            .collect();

        let mut drop_set: HashSet<NodeId> = HashSet::new();
        for leaf in leaves {
            let mut branch_unpinned: Vec<(u8, u64, usize, NodeId)> = Vec::new();
            let mut cur = Some(leaf);
            while let Some(nid) = cur {
                let n = self.node(nid);
                if let Some(cp) = n.checkpoint.as_ref() {
                    if !cp.is_pinned() {
                        let priority = match cp.kind {
                            CheckpointKind::TurnEnd => 2u8,
                            CheckpointKind::Manual => 1u8,
                            CheckpointKind::Periodic => 0u8,
                            CheckpointKind::PinnedRoot => 3u8,
                        };
                        branch_unpinned.push((priority, cp.last_access_tick, cp.token_len, nid));
                    }
                }
                cur = n.parent;
            }
            if branch_unpinned.len() > max_per_branch {
                // Keep highest priority, then most recent access, then deepest token offset.
                branch_unpinned.sort_by(|a, b| b.cmp(a));
                for &(_, _, _, nid) in &branch_unpinned[max_per_branch..] {
                    drop_set.insert(nid);
                }
            }
        }

        let mut removed = 0usize;
        let mut to_prune: Vec<NodeId> = drop_set.into_iter().collect();
        to_prune.sort_by_key(|n| n.0);
        for nid in to_prune {
            if let Some(Some(node)) = self.nodes.get_mut(nid.0) {
                if let Some(cp) = node.checkpoint.as_ref() {
                    if !cp.is_pinned() {
                        node.checkpoint = None;
                        removed += 1;
                    }
                }
            }
        }
        if removed > 0 {
            self.compactions += 1;
            self.cleanup_empty_nodes();
        }
        removed
    }

    fn prune_and_compress_from(&mut self, start: NodeId) {
        let mut cur = Some(start);
        while let Some(nid) = cur {
            if nid == NodeId::ROOT {
                break;
            }
            let Some(node) = self.nodes[nid.0].as_ref() else {
                break;
            };
            let parent = node.parent;
            if node.checkpoint.is_none() && node.children.is_empty() {
                let first_tok = node.edge_tokens[0];
                if let Some(pid) = parent {
                    self.node_mut(pid).children.remove(&first_tok);
                }
                self.nodes[nid.0] = None;
                self.free_list.push(nid.0);
                cur = parent;
                continue;
            }
            if node.checkpoint.is_none() && node.children.len() == 1 {
                let child_id = *node.children.values().next().unwrap();
                let first_tok = node.edge_tokens[0];
                let prefix = self.node_mut(nid).edge_tokens.clone();
                let merged_tick = self.node(nid).last_access_tick;
                {
                    let child = self.node_mut(child_id);
                    let mut combined = prefix;
                    combined.extend_from_slice(&child.edge_tokens);
                    child.edge_tokens = combined;
                    child.parent = parent;
                    child.last_access_tick = child.last_access_tick.max(merged_tick);
                }
                if let Some(pid) = parent {
                    self.node_mut(pid).children.insert(first_tok, child_id);
                }
                self.nodes[nid.0] = None;
                self.free_list.push(nid.0);
            }
            break;
        }
    }

    fn cleanup_empty_nodes(&mut self) {
        let mut candidates: Vec<(usize, NodeId)> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                let node = slot.as_ref()?;
                if idx != 0 && node.checkpoint.is_none() {
                    Some((node.depth_tokens, NodeId(idx)))
                } else {
                    None
                }
            })
            .collect();
        // Process deepest nodes first so chains collapse cleanly in one pass.
        candidates.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, nid) in candidates {
            self.prune_and_compress_from(nid);
        }
    }

    /// Return current tree and memory accounting telemetry.
    pub fn stats(&self) -> HybridRadixStats {
        let mut live_nodes = 0usize;
        let mut checkpoints = 0usize;
        let mut pinned_checkpoints = 0usize;
        for slot in &self.nodes {
            let Some(node) = slot.as_ref() else { continue };
            live_nodes += 1;
            if let Some(cp) = node.checkpoint.as_ref() {
                checkpoints += 1;
                if cp.is_pinned() {
                    pinned_checkpoints += 1;
                }
            }
        }
        HybridRadixStats {
            live_nodes,
            checkpoints,
            pinned_checkpoints,
            unique_bytes: self.unique_allocated_bytes(),
            logical_bytes: self.logical_referenced_bytes(),
            evictions: self.evictions,
            compactions: self.compactions,
            hits: self.hits,
            misses: self.misses,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_seq(start: u32, len: usize) -> Vec<u32> {
        (0..len).map(|i| start + i as u32).collect()
    }

    fn make_kv_chain(start_id: u64, n_blocks: usize, block_tokens: usize, block_bytes: usize) -> Vec<Arc<KvBlockHandle>> {
        (0..n_blocks)
            .map(|i| Arc::new(KvBlockHandle::new(start_id + i as u64, block_tokens, block_bytes)))
            .collect()
    }

    fn make_dn(tag: f32, layers: usize, conv: usize, ssm: usize) -> Arc<DeltaNetStateSnapshot> {
        let ls = (0..layers)
            .map(|l| DeltaNetLayerSnapshot {
                conv_state: vec![tag + l as f32; conv],
                ssm_state: vec![tag * 2.0 + l as f32; ssm],
            })
            .collect();
        Arc::new(DeltaNetStateSnapshot::new(ls))
    }

    #[test]
    fn test_four_parallel_hermes_chats_share_3k_pinned_root_zero_double_count() {
        // 3072-token system prompt + tool schemas (48 blocks x 64 tokens x 1024 B = 48 KiB KV)
        let sys_tokens = make_seq(10_000, 3072);
        let sys_kv = KvBlockRefs::new(make_kv_chain(1, 48, 64, 1024));
        let sys_dn = make_dn(1.0, 2, 16, 64); // 2 * (16+64) * 4 = 640 B
        let sys_unique = sys_dn.byte_len() + sys_kv.logical_bytes();

        let cfg = HybridRadixConfig {
            max_bytes: 1024 * 1024,
            checkpoint_interval: 512,
            max_checkpoints_per_branch: 4,
        };
        let mut cache = HybridRadixCache::new(cfg);
        let root_cp_id = cache.pin_root(&sys_tokens, Arc::clone(&sys_dn), sys_kv.clone());
        assert_eq!(cache.unique_allocated_bytes(), sys_unique);

        // Simulate 4 parallel multi-turn Hermes conversations sharing the exact 3K root.
        let mut branch_tail_bytes = 0usize;
        let mut full_prompts: Vec<Vec<u32>> = Vec::new();
        for chat in 0..4u32 {
            let mut turn1 = sys_tokens.clone();
            turn1.extend(make_seq(20_000 + chat * 1_000, 128));
            let m1 = cache.match_longest_restorable(&turn1);
            assert_eq!(m1.matched_node, root_cp_id);
            assert_eq!(m1.restored_tokens, 3072);
            assert_eq!(m1.delta_tokens, 128);
            assert!(!m1.requires_full_prefill);

            let kv1 = sys_kv.cow_extend(make_kv_chain(1_000 + chat as u64 * 100, 2, 64, 1024));
            let dn1 = make_dn(10.0 + chat as f32, 2, 16, 64);
            branch_tail_bytes += dn1.byte_len() + 2 * 1024;
            cache.insert_checkpoint(
                &turn1,
                HybridCheckpoint::new(turn1.len(), CheckpointKind::TurnEnd, false, dn1, kv1.clone()),
            );

            // Turn 2 appends another 256 tokens onto Turn 1 via copy-on-write KV refs.
            let mut turn2 = turn1.clone();
            turn2.extend(make_seq(30_000 + chat * 1_000, 256));
            let m2 = cache.match_longest_restorable(&turn2);
            assert_eq!(m2.restored_tokens, 3072 + 128);
            assert_eq!(m2.delta_tokens, 256);

            let kv2 = kv1.cow_extend(make_kv_chain(2_000 + chat as u64 * 100, 4, 64, 1024));
            let dn2 = make_dn(20.0 + chat as f32, 2, 16, 64);
            branch_tail_bytes += dn2.byte_len() + 4 * 1024;
            cache.insert_checkpoint(
                &turn2,
                HybridCheckpoint::new(turn2.len(), CheckpointKind::TurnEnd, false, dn2, kv2),
            );
            full_prompts.push(turn2);
        }

        let st = cache.stats();
        assert_eq!(st.pinned_checkpoints, 1);
        assert_eq!(st.checkpoints, 1 + 8);
        assert_eq!(st.unique_bytes, sys_unique + branch_tail_bytes);
        // Logical bytes double-count the shared 3K root across all 9 checkpoints!
        assert!(
            st.logical_bytes > st.unique_bytes + 7 * sys_unique,
            "expected massive CoW savings: logical={} unique={}",
            st.logical_bytes,
            st.unique_bytes
        );

        // Turn 3 lookup on chat 2 matches full turn 2 exactly.
        let mut turn3 = full_prompts[2].clone();
        turn3.extend(make_seq(50_000, 37));
        let m3 = cache.match_longest_restorable(&turn3);
        assert_eq!(m3.restored_tokens, 3072 + 128 + 256);
        assert_eq!(m3.delta_tokens, 37);
        assert_eq!(m3.checkpoint.unwrap().deltanet_state.layers[0].conv_state[0], 22.0);
    }

    #[test]
    fn test_radix_branch_split_and_restorable_stop_before_uncheckpointed_tokens() {
        let mut cache = HybridRadixCache::new(HybridRadixConfig::default());
        let root_tok = make_seq(1, 10);
        let root_dn = make_dn(1.0, 1, 4, 4); // 32 B
        cache.pin_root(&root_tok, root_dn, KvBlockRefs::default());

        // Extend with KV-only tokens (no recurrent checkpoint at len 20).
        let ext_tok = make_seq(1, 20);
        cache.insert_tokens(&ext_tok);

        // Branch inside the uncheckpointed edge at len 15.
        let mut fork = make_seq(1, 15);
        fork.extend_from_slice(&[999, 1000, 1001]);
        let m = cache.match_longest_restorable(&fork);
        assert_eq!(m.longest_radix_tokens, 15);
        assert_eq!(m.restored_tokens, 10, "must stop at deepest valid DeltaNet checkpoint");
        assert_eq!(m.delta_tokens, 8);

        // Attach a TurnEnd checkpoint at the fork and confirm rollback to root still works on sibling.
        cache.insert_checkpoint(
            &fork,
            HybridCheckpoint::new(fork.len(), CheckpointKind::TurnEnd, false, make_dn(5.0, 1, 4, 4), KvBlockRefs::default()),
        );
        let mut sib = make_seq(1, 15);
        sib.extend_from_slice(&[777]);
        let m_sib = cache.match_longest_restorable(&sib);
        assert_eq!(m_sib.longest_radix_tokens, 15);
        assert_eq!(m_sib.restored_tokens, 10);
        assert_eq!(m_sib.delta_tokens, 6);

        let m_fork = cache.match_longest_restorable(&fork);
        assert_eq!(m_fork.restored_tokens, 18);
        assert_eq!(m_fork.delta_tokens, 0);
    }

    #[test]
    fn test_allocation_aware_lru_eviction_never_evicts_pinned_root() {
        let sys_tok = make_seq(100, 64);
        let sys_dn = make_dn(1.0, 1, 8, 8); // 64 B
        let sys_kv = KvBlockRefs::new(make_kv_chain(1, 2, 32, 256)); // 512 B
        let sys_bytes = sys_dn.byte_len() + sys_kv.logical_bytes(); // 576 B

        // Budget holds root (576 B) + ONE branch tail (~320 B) = 960 B.
        let cfg = HybridRadixConfig {
            max_bytes: 960,
            checkpoint_interval: 32,
            max_checkpoints_per_branch: 4,
        };
        let mut cache = HybridRadixCache::new(cfg);
        cache.pin_root(&sys_tok, Arc::clone(&sys_dn), sys_kv.clone());

        let mut b1 = sys_tok.clone();
        b1.extend(make_seq(200, 32));
        cache.insert_checkpoint(
            &b1,
            HybridCheckpoint::new(
                b1.len(),
                CheckpointKind::TurnEnd,
                false,
                make_dn(2.0, 1, 8, 8), // 64 B
                sys_kv.cow_extend(make_kv_chain(10, 1, 32, 256)), // +256 B -> total 896 B
            ),
        );
        assert!(cache.unique_allocated_bytes() <= 960);

        // Touch b1 so it stays newer than b2 when b3 arrives (Wait: first insert b2 -> evicts b1).
        let mut b2 = sys_tok.clone();
        b2.extend(make_seq(300, 32));
        cache.insert_checkpoint(
            &b2,
            HybridCheckpoint::new(
                b2.len(),
                CheckpointKind::TurnEnd,
                false,
                make_dn(3.0, 1, 8, 8),
                sys_kv.cow_extend(make_kv_chain(20, 1, 32, 256)),
            ),
        );
        assert!(cache.unique_allocated_bytes() <= 960);
        assert_eq!(cache.match_longest_restorable(&sys_tok).restored_tokens, 64);
        assert_eq!(cache.match_longest_restorable(&b1).restored_tokens, 64, "b1 must be evicted");
        assert_eq!(cache.match_longest_restorable(&b2).restored_tokens, 96, "b2 must survive");

        // Tightening budget below pinned root size evicts b2 but NEVER evicts pinned root.
        let evicted = cache.evict_to_budget(100);
        assert_eq!(evicted, 1);
        assert_eq!(cache.stats().pinned_checkpoints, 1);
        assert_eq!(cache.unique_allocated_bytes(), sys_bytes);
        assert_eq!(cache.match_longest_restorable(&sys_tok).restored_tokens, 64);
    }

    #[test]
    fn test_compact_checkpoints_keeps_pinned_and_turn_end_and_merges_edges() {
        let cfg = HybridRadixConfig {
            max_bytes: 1024 * 1024,
            checkpoint_interval: 512,
            max_checkpoints_per_branch: 2,
        };
        let mut cache = HybridRadixCache::new(cfg);
        let root = make_seq(0, 512);
        let root_dn = make_dn(0.0, 1, 4, 4);
        cache.pin_root(&root, Arc::clone(&root_dn), KvBlockRefs::default());

        // Add 4 periodic snapshots + 1 turn-end snapshot along a single chain.
        for step in 1..=4usize {
            let seq = make_seq(0, 512 + step * 512);
            cache.insert_checkpoint(
                &seq,
                HybridCheckpoint::new(
                    seq.len(),
                    CheckpointKind::Periodic,
                    false,
                    make_dn(step as f32, 1, 4, 4),
                    KvBlockRefs::default(),
                ),
            );
        }
        let turn_end = make_seq(0, 512 + 5 * 512);
        cache.insert_checkpoint(
            &turn_end,
            HybridCheckpoint::new(
                turn_end.len(),
                CheckpointKind::TurnEnd,
                false,
                make_dn(99.0, 1, 4, 4),
                KvBlockRefs::default(),
            ),
        );

        let removed = cache.compact_checkpoints(2);
        assert_eq!(removed, 3);
        let st = cache.stats();
        assert_eq!(st.pinned_checkpoints, 1);
        assert_eq!(st.checkpoints, 3); // pinned root + TurnEnd + 1 newest periodic
        // TurnEnd and pinned root must still match exactly after path compression!
        let m_end = cache.match_longest_restorable(&turn_end);
        assert_eq!(m_end.restored_tokens, turn_end.len());
        assert_eq!(m_end.checkpoint.unwrap().kind, CheckpointKind::TurnEnd);
        let m_root = cache.match_longest_restorable(&root);
        assert_eq!(m_root.restored_tokens, root.len());
    }

    #[test]
    fn test_eviction_prefers_reclaiming_unique_bytes_over_shared_alias() {
        let mut cache = HybridRadixCache::new(HybridRadixConfig {
            max_bytes: 0, // manual eviction trigger
            checkpoint_interval: 64,
            max_checkpoints_per_branch: 4,
        });
        let shared_dn = make_dn(7.0, 1, 8, 8); // 64 B
        let unique_dn = make_dn(8.0, 1, 32, 32); // 256 B
        let root_seq = make_seq(1, 10);
        cache.pin_root(&root_seq, Arc::clone(&shared_dn), KvBlockRefs::default());

        // Older alias shares `shared_dn` with the pinned root (reclaimable = 0 B!).
        let mut alias_seq = root_seq.clone();
        alias_seq.push(100);
        cache.insert_checkpoint(
            &alias_seq,
            HybridCheckpoint::new(alias_seq.len(), CheckpointKind::Manual, false, Arc::clone(&shared_dn), KvBlockRefs::default()),
        );
        // Newer branch owns `unique_dn` exclusively (reclaimable = 256 B!).
        let mut own_seq = root_seq.clone();
        own_seq.push(200);
        cache.insert_checkpoint(
            &own_seq,
            HybridCheckpoint::new(own_seq.len(), CheckpointKind::TurnEnd, false, unique_dn, KvBlockRefs::default()),
        );
        assert_eq!(cache.unique_allocated_bytes(), 64 + 256);

        let evicted = cache.evict_to_budget(64);
        assert_eq!(evicted, 1, "must evict the unique-byte owner in 1 step, not waste a step on 0B alias");
        assert_eq!(cache.unique_allocated_bytes(), 64);
        assert_eq!(cache.match_longest_restorable(&alias_seq).restored_tokens, alias_seq.len());
        assert_eq!(cache.match_longest_restorable(&own_seq).restored_tokens, 10);
    }

    #[test]
    fn test_should_checkpoint_policy_and_cold_miss() {
        let cfg = HybridRadixConfig {
            max_bytes: 4096,
            checkpoint_interval: 512,
            max_checkpoints_per_branch: 4,
        };
        assert_eq!(cfg.should_checkpoint(0, 256, false), None);
        assert_eq!(cfg.should_checkpoint(0, 512, false), Some(CheckpointKind::Periodic));
        assert_eq!(cfg.should_checkpoint(512, 600, true), Some(CheckpointKind::TurnEnd));
        assert_eq!(cfg.should_checkpoint(512, 512, true), None);

        let mut cache = HybridRadixCache::new(cfg);
        let m = cache.match_longest_restorable(&[1, 2, 3]);
        assert!(m.requires_full_prefill);
        assert_eq!(m.restored_tokens, 0);
        assert_eq!(m.delta_tokens, 3);
        assert_eq!(cache.stats().misses, 1);
    }
}
