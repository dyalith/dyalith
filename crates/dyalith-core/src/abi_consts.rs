//! Model-agnostic kernel ABI record layout and stride constants (`std`-only, zero deps).

/// PR #32 Pillar 1: Exact per-shard vocab reduction constants (`528 B/row/shard`, `245×` smaller than `129 KB` logits!).
pub const VOCAB_SHARD_TOPK: usize = 64;
pub const VOCAB_SHARD_RECORD_BYTES: usize = 16 + VOCAB_SHARD_TOPK * 8; // 528 B (16-byte aligned!)
pub const VOCAB_SHARD_RECORD_U32S: usize = VOCAB_SHARD_RECORD_BYTES / 4; // 132 u32s

/// Compute `u32`-aligned 2-bit scale row stride in bytes for `k` columns (`k % 32 == 0`).
#[inline]
pub const fn mxfp4_s2bit_row_stride(k: usize) -> usize {
    let nb = k / 32;
    let raw_bytes = (nb + 3) / 4;
    (raw_bytes + 3) & !3
}
