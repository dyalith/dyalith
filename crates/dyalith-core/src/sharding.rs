//! Exact uneven-head and block-aligned Tensor Parallel (`TP`) sharding helpers.
//!
//! Enables arbitrary GPU counts (notably `TP = 3` on power-of-2 head models such as
//! Qwen3.5 `16Q/4KV`, Qwen3.8-27B `24Q/4KV`, Qwen4-35B-A3B `16Q/2KV`, and
//! DeepSeek-V4.1-Flash `64Q` / `8 O_GROUPS` / `32 index_heads`) while remaining
//! **100% identical** to uniform `dim / tp` partitioning whenever `dim % tp == 0`.

/// Exact per-rank Full-GQA head assignment guaranteeing whole KV-group ownership
/// (no rank ever crosses a KV-head boundary, so `q_count == kv_count * gqa_ratio`
/// holds identically on every rank with zero attention-kernel changes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GqaRankShard {
    pub q_start: usize,
    pub q_count: usize,
    pub kv_start: usize,
    pub kv_count: usize,
    pub gqa_ratio: usize,
}

/// Partition `total` elements into `tp` contiguous shards `(start, count)` where every
/// rank's `count` is an exact multiple of `block_align`.
///
/// Remainder blocks are distributed to the lowest ranks (`0..rem`), so rank 0 always
/// holds the maximum shard size (`split_blocks_max`).
/// When `total % (tp * block_align) == 0`, returns exact `(rank * total / tp, total / tp)`.
///
/// # Examples (with `block_align = 32`, `tp = 3`)
/// - `12288` -> `[4096, 4096, 4096]`
/// - `17408` (`544` blocks) -> `[5824, 5792, 5792]` (`182, 181, 181` blocks)
/// - `3584` (`112` blocks) -> `[1216, 1184, 1184]` (`38, 37, 37` blocks)
/// - `512` (`16` blocks) -> `[192, 160, 160]` (`6, 5, 5` blocks)
/// - `2304` (`72` blocks) -> `[768, 768, 768]`
#[inline]
pub fn split_blocks_uneven(total: usize, block_align: usize, rank: usize, tp: usize) -> (usize, usize) {
    assert!(tp >= 1, "tp must be >= 1");
    assert!(rank < tp, "rank {rank} out of range for tp={tp}");
    assert!(block_align >= 1, "block_align must be >= 1");
    assert!(
        total % block_align == 0,
        "total {total} is not a multiple of block_align {block_align}"
    );
    let blocks = total / block_align;
    let base = blocks / tp;
    let rem = blocks % tp;
    let b_start = rank * base + rank.min(rem);
    let b_count = base + usize::from(rank < rem);
    (b_start * block_align, b_count * block_align)
}

/// Maximum shard size across all `tp` ranks for `split_blocks_uneven(total, block_align, rank, tp)`.
#[inline]
pub fn split_blocks_max(total: usize, block_align: usize, tp: usize) -> usize {
    split_blocks_uneven(total, block_align, 0, tp).1
}

/// Partition an FFN intermediate dimension across `tp` ranks, preferring `256`-element
/// superblock alignment whenever `total % 256 == 0 && total / 256 >= tp` so GGUF
/// superblock formats (`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ3_*`/`IQ2_*`/`Q2_K`/`Q3_K`)
/// stay zero-expansion across all ranks on uneven `TP` (e.g., `17408` @ `TP=3` ->
/// `[5888, 5888, 5632]` instead of `[5824, 5792, 5792]`), falling back to `32`-element
/// alignment otherwise. When `total % (tp * 256) == 0`, returns the exact uniform split.
#[inline]
pub fn split_ffn_uneven(total: usize, rank: usize, tp: usize) -> (usize, usize) {
    let align = if total % 256 == 0 && total / 256 >= tp {
        256
    } else {
        32
    };
    split_blocks_uneven(total, align, rank, tp)
}

/// Check whether `tp` GPUs can shard `(n_heads, n_kv_heads)` via [`split_gqa_uneven`]
/// such that every rank receives at least 1 Q head and 1 KV head without crossing a KV boundary.
#[inline]
pub fn can_shard_gqa_uneven(n_heads: usize, n_kv_heads: usize, tp: usize) -> bool {
    if tp == 0 || n_kv_heads == 0 || n_heads == 0 || n_heads % n_kv_heads != 0 {
        return false;
    }
    if n_kv_heads >= tp {
        true
    } else {
        let native_ratio = n_heads / n_kv_heads;
        let max_ranks_per_kv = (tp + n_kv_heads - 1) / n_kv_heads;
        native_ratio >= max_ranks_per_kv
    }
}

/// Partition `(n_heads, n_kv_heads)` across `tp` ranks with exact per-rank `q_count / kv_count`:
///
/// - When `n_kv_heads >= tp`: **whole-KV-group sharding** (zero KV cache duplication!).
///   Each rank owns contiguous KV heads from `split_blocks_uneven(n_kv_heads, 1, rank, tp)`
///   and all of their Q heads, preserving the model's native `gqa_ratio = n_heads / n_kv_heads`.
///   - `16Q/4KV`, `tp=3` -> `[8Q/2KV, 4Q/1KV, 4Q/1KV]` (`gqa_ratio = 4` on all ranks)
///   - `24Q/4KV`, `tp=3` -> `[12Q/2KV, 6Q/1KV, 6Q/1KV]` (`gqa_ratio = 6` on all ranks)
/// - When `n_kv_heads < tp`: partitions `tp` ranks across the `n_kv_heads` KV groups (placing
///   extra replicated ranks on the lower KV groups so the higher rank carries the larger Q shard,
///   naturally balancing uneven FFN/DeltaNet remainders on rank 0).
///   - `8Q/2KV`, `tp=3` -> `[2Q/kv0, 2Q/kv0, 4Q/kv1]` (`gqa_ratio = [2, 2, 4]`)
///   - `16Q/2KV`, `tp=3` -> `[4Q/kv0, 4Q/kv0, 8Q/kv1]` (`gqa_ratio = [4, 4, 8]`)
///   - `8Q/2KV`, `tp=4` -> `[2Q/kv0, 2Q/kv0, 2Q/kv1, 2Q/kv1]` (identical to uniform!)
#[inline]
pub fn split_gqa_uneven(n_heads: usize, n_kv_heads: usize, rank: usize, tp: usize) -> GqaRankShard {
    assert!(tp >= 1, "tp must be >= 1");
    assert!(rank < tp, "rank {rank} out of range for tp={tp}");
    assert!(n_kv_heads >= 1 && n_heads % n_kv_heads == 0, "invalid GQA {n_heads}Q/{n_kv_heads}KV");
    let native_ratio = n_heads / n_kv_heads;
    if n_kv_heads >= tp {
        let (kv_start, kv_count) = split_blocks_uneven(n_kv_heads, 1, rank, tp);
        GqaRankShard {
            q_start: kv_start * native_ratio,
            q_count: kv_count * native_ratio,
            kv_start,
            kv_count,
            gqa_ratio: native_ratio,
        }
    } else {
        // Assign KV head `k` a contiguous slice of `r_cnt_k` ranks (`base + 1` for `k < rem`).
        let base_r = tp / n_kv_heads;
        let rem_r = tp % n_kv_heads;
        let mut r_cursor = 0usize;
        for k in 0..n_kv_heads {
            let r_cnt = base_r + usize::from(k < rem_r);
            if rank < r_cursor + r_cnt {
                let local_r = rank - r_cursor;
                let (lq_start, lq_count) = split_blocks_uneven(native_ratio, 1, local_r, r_cnt);
                return GqaRankShard {
                    q_start: k * native_ratio + lq_start,
                    q_count: lq_count,
                    kv_start: k,
                    kv_count: 1,
                    gqa_ratio: lq_count,
                };
            }
            r_cursor += r_cnt;
        }
        unreachable!("rank {rank} < tp {tp} must match a KV group")
    }
}

/// Partition Gated DeltaNet `(h_k, h_v)` heads across `tp` ranks, returning
/// `(hk_start, hk_count, hv_start, hv_count)`.
///
/// Preserves the exact integer `v_per_k = h_v / h_k` ratio and DeltaNet group independence
/// on every rank (zero changes required to `conv1d` or `deltanet_step` kernels).
///
/// # Examples (`tp = 3`)
/// - `16 H_k / 16 H_v` (`0.8B`) -> `K=[6, 5, 5]`, `V=[6, 5, 5]`
/// - `16 H_k / 32 H_v` (`9B` / `35B-A3B`) -> `K=[6, 5, 5]`, `V=[12, 10, 10]`
/// - `16 H_k / 48 H_v` (`27B`) -> `K=[6, 5, 5]`, `V=[18, 15, 15]`
#[inline]
pub fn split_deltanet_uneven(
    h_k: usize,
    h_v: usize,
    rank: usize,
    tp: usize,
) -> (usize, usize, usize, usize) {
    assert!(tp >= 1, "tp must be >= 1");
    assert!(rank < tp, "rank {rank} out of range for tp={tp}");
    assert!(h_k >= 1 && h_v % h_k == 0, "invalid DeltaNet {h_k}Hk/{h_v}Hv");
    let v_per_k = h_v / h_k;
    let (hk_start, hk_count) = split_blocks_uneven(h_k, 1, rank, tp);
    (hk_start, hk_count, hk_start * v_per_k, hk_count * v_per_k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_blocks_uneven_examples() {
        let collect = |total: usize, align: usize, tp: usize| -> Vec<(usize, usize)> {
            (0..tp)
                .map(|r| split_blocks_uneven(total, align, r, tp))
                .collect()
        };
        assert_eq!(collect(12288, 32, 3), vec![(0, 4096), (4096, 4096), (8192, 4096)]);
        assert_eq!(
            (0..3).map(|r| split_ffn_uneven(17408, r, 3)).collect::<Vec<_>>(),
            vec![(0, 5888), (5888, 5888), (11776, 5632)]
        );
        assert_eq!(
            (0..4).map(|r| split_ffn_uneven(17408, r, 4)).collect::<Vec<_>>(),
            vec![(0, 4352), (4352, 4352), (8704, 4352), (13056, 4352)]
        );
        assert_eq!(
            (0..3).map(|r| split_ffn_uneven(512, r, 3)).collect::<Vec<_>>(),
            vec![(0, 192), (192, 160), (352, 160)]
        );
        assert_eq!(collect(17408, 32, 3), vec![(0, 5824), (5824, 5792), (11616, 5792)]);
        assert_eq!(collect(3584, 32, 3), vec![(0, 1216), (1216, 1184), (2400, 1184)]);
        assert_eq!(collect(512, 32, 3), vec![(0, 192), (192, 160), (352, 160)]);
        assert_eq!(collect(2304, 32, 3), vec![(0, 768), (768, 768), (1536, 768)]);
        assert_eq!(collect(25600, 64, 3), vec![(0, 8576), (8576, 8512), (17088, 8512)]);
        assert_eq!(collect(129280, 64, 3), vec![(0, 43136), (43136, 43072), (86208, 43072)]);
        assert_eq!(collect(248320, 32, 3), vec![(0, 82784), (82784, 82784), (165568, 82752)]);
        assert_eq!(collect(32, 1, 3), vec![(0, 11), (11, 11), (22, 10)]);
        assert_eq!(collect(8, 1, 3), vec![(0, 3), (3, 3), (6, 2)]);
        assert_eq!(collect(128, 1, 3), vec![(0, 43), (43, 43), (86, 42)]);
        assert_eq!(split_blocks_max(17408, 32, 3), 5824);

        // Even cases stay 100% identical to uniform `total / tp`.
        for &(total, align) in &[(12288, 32), (17408, 32), (3584, 32), (512, 32), (2304, 32)] {
            for tp in [1usize, 2, 4] {
                let per = total / tp;
                assert_eq!(per % align, 0);
                for r in 0..tp {
                    assert_eq!(split_blocks_uneven(total, align, r, tp), (r * per, per));
                }
            }
        }
    }

    #[test]
    fn test_split_gqa_uneven_partition_and_even_compat() {
        // Whole KV groups (`n_kv_heads >= tp`)
        assert_eq!(
            (0..3).map(|r| split_gqa_uneven(16, 4, r, 3)).collect::<Vec<_>>(),
            vec![
                GqaRankShard { q_start: 0, q_count: 8, kv_start: 0, kv_count: 2, gqa_ratio: 4 },
                GqaRankShard { q_start: 8, q_count: 4, kv_start: 2, kv_count: 1, gqa_ratio: 4 },
                GqaRankShard { q_start: 12, q_count: 4, kv_start: 3, kv_count: 1, gqa_ratio: 4 },
            ]
        );
        assert_eq!(
            (0..3).map(|r| split_gqa_uneven(24, 4, r, 3)).collect::<Vec<_>>(),
            vec![
                GqaRankShard { q_start: 0, q_count: 12, kv_start: 0, kv_count: 2, gqa_ratio: 6 },
                GqaRankShard { q_start: 12, q_count: 6, kv_start: 2, kv_count: 1, gqa_ratio: 6 },
                GqaRankShard { q_start: 18, q_count: 6, kv_start: 3, kv_count: 1, gqa_ratio: 6 },
            ]
        );
        // Replicated KV (`n_kv_heads < tp`)
        assert_eq!(
            (0..3).map(|r| split_gqa_uneven(8, 2, r, 3)).collect::<Vec<_>>(),
            vec![
                GqaRankShard { q_start: 0, q_count: 2, kv_start: 0, kv_count: 1, gqa_ratio: 2 },
                GqaRankShard { q_start: 2, q_count: 2, kv_start: 0, kv_count: 1, gqa_ratio: 2 },
                GqaRankShard { q_start: 4, q_count: 4, kv_start: 1, kv_count: 1, gqa_ratio: 4 },
            ]
        );
        assert_eq!(
            (0..3).map(|r| split_gqa_uneven(16, 2, r, 3)).collect::<Vec<_>>(),
            vec![
                GqaRankShard { q_start: 0, q_count: 4, kv_start: 0, kv_count: 1, gqa_ratio: 4 },
                GqaRankShard { q_start: 4, q_count: 4, kv_start: 0, kv_count: 1, gqa_ratio: 4 },
                GqaRankShard { q_start: 8, q_count: 8, kv_start: 1, kv_count: 1, gqa_ratio: 8 },
            ]
        );
        // Uniform TP=1,2,4 exact match
        for r in 0..4 {
            assert_eq!(
                split_gqa_uneven(24, 4, r, 4),
                GqaRankShard { q_start: r * 6, q_count: 6, kv_start: r, kv_count: 1, gqa_ratio: 6 }
            );
            assert_eq!(
                split_gqa_uneven(8, 2, r, 4),
                GqaRankShard { q_start: r * 2, q_count: 2, kv_start: r / 2, kv_count: 1, gqa_ratio: 2 }
            );
        }
        assert!(can_shard_gqa_uneven(8, 2, 3));
        assert!(can_shard_gqa_uneven(16, 4, 3));
        assert!(can_shard_gqa_uneven(24, 4, 3));
        assert!(can_shard_gqa_uneven(16, 2, 3));
        assert!(!can_shard_gqa_uneven(2, 1, 3));
        assert!(!can_shard_gqa_uneven(8, 2, 0));
    }

    #[test]
    fn test_split_deltanet_uneven_examples() {
        assert_eq!(
            (0..3).map(|r| split_deltanet_uneven(16, 16, r, 3)).collect::<Vec<_>>(),
            vec![(0, 6, 0, 6), (6, 5, 6, 5), (11, 5, 11, 5)]
        );
        assert_eq!(
            (0..3).map(|r| split_deltanet_uneven(16, 32, r, 3)).collect::<Vec<_>>(),
            vec![(0, 6, 0, 12), (6, 5, 12, 10), (11, 5, 22, 10)]
        );
        assert_eq!(
            (0..3).map(|r| split_deltanet_uneven(16, 48, r, 3)).collect::<Vec<_>>(),
            vec![(0, 6, 0, 18), (6, 5, 18, 15), (11, 5, 33, 15)]
        );
        for r in 0..4 {
            assert_eq!(split_deltanet_uneven(16, 48, r, 4), (r * 4, 4, r * 12, 12));
        }
    }

    fn det_f32(seed: u64, i: usize, j: usize) -> f32 {
        let mut x = seed
            .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add((j as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (((x as u32) >> 8) as f32) / (1u32 << 24) as f32 * 0.5 - 0.25
    }

    #[inline]
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    #[test]
    fn test_tp3_swiglu_ffn_numerical_parity_all_models() {
        // Test real model FFN dims (`inter=3584, 12288, 17408, 512, 2304`) with a compact H=16 input
        // proving TP=3 uneven 32-aligned sharding matches TP=1 to < 1e-5!
        let h = 16usize;
        let x: Vec<f32> = (0..h).map(|k| det_f32(101, 0, k)).collect();
        for &(label, inter) in &[
            ("Qwen3.5-0.8B", 3584usize),
            ("Qwen3.5-9B", 12288),
            ("Qwen3.8-27B", 17408),
            ("Qwen4-35B-A3B", 512),
            ("DS4-Shared", 2304),
        ] {
            let mut wg = vec![0.0f32; inter * h];
            let mut wu = vec![0.0f32; inter * h];
            let mut wd = vec![0.0f32; h * inter];
            for r in 0..inter {
                for c in 0..h {
                    wg[r * h + c] = det_f32(11 + inter as u64, r, c) * 0.05;
                    wu[r * h + c] = det_f32(23 + inter as u64, r, c) * 0.05;
                    wd[c * inter + r] = det_f32(37 + inter as u64, c, r) * 0.05;
                }
            }
            // TP=1 reference
            let mut ref_out = vec![0.0f32; h];
            let mut act = vec![0.0f32; inter];
            for r in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..h {
                    g += wg[r * h + c] * x[c];
                    u += wu[r * h + c] * x[c];
                }
                act[r] = silu(g) * u;
            }
            for o in 0..h {
                let mut s = 0.0f32;
                for r in 0..inter {
                    s += wd[o * inter + r] * act[r];
                }
                ref_out[o] = s;
            }
            // TP=3 uneven 32-aligned sharded + sum AllReduce
            let mut tp3_out = vec![0.0f32; h];
            let mut total_cols = 0usize;
            for rank in 0..3 {
                let (s, cnt) = split_blocks_uneven(inter, 32, rank, 3);
                assert_eq!(cnt % 32, 0);
                assert_eq!(s, total_cols);
                total_cols += cnt;
                let mut local_act = vec![0.0f32; cnt];
                for lr in 0..cnt {
                    let r = s + lr;
                    let mut g = 0.0f32;
                    let mut u = 0.0f32;
                    for c in 0..h {
                        g += wg[r * h + c] * x[c];
                        u += wu[r * h + c] * x[c];
                    }
                    local_act[lr] = silu(g) * u;
                }
                for o in 0..h {
                    let mut part = 0.0f32;
                    for lr in 0..cnt {
                        part += wd[o * inter + (s + lr)] * local_act[lr];
                    }
                    tp3_out[o] += part;
                }
            }
            assert_eq!(total_cols, inter);
            let max_abs = ref_out
                .iter()
                .zip(tp3_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs < 1e-5, "{label} (inter={inter}) max_abs={max_abs}");
        }
    }

    #[test]
    fn test_tp3_gqa_and_deltanet_numerical_parity_all_models() {
        // 1. Full GQA attention + row-parallel w_o parity for all 4 Qwen/Qwen4 head layouts.
        let h = 16usize;
        let d = 8usize;
        let seq = 4usize;
        let scale = 1.0f32 / (d as f32).sqrt();
        for &(label, n_q, n_kv) in &[
            ("Qwen3.5-0.8B", 8usize, 2usize),
            ("Qwen3.5-9B", 16, 4),
            ("Qwen3.8-27B", 24, 4),
            ("Qwen4-35B-A3B", 16, 2),
        ] {
            let q: Vec<f32> = (0..n_q * d).map(|i| det_f32(201 + n_q as u64, 0, i)).collect();
            let k: Vec<f32> = (0..seq * n_kv * d).map(|i| det_f32(211 + n_kv as u64, 0, i)).collect();
            let v: Vec<f32> = (0..seq * n_kv * d).map(|i| det_f32(223 + n_kv as u64, 0, i)).collect();
            let wo: Vec<f32> = (0..h * n_q * d).map(|i| det_f32(229, i / (n_q * d), i % (n_q * d))).collect();
            let native_ratio = n_q / n_kv;
            let attn_head = |qh: usize, kvh: usize| -> Vec<f32> {
                let mut scores = vec![0.0f32; seq];
                let mut mx = f32::NEG_INFINITY;
                for t in 0..seq {
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += q[qh * d + j] * k[(t * n_kv + kvh) * d + j];
                    }
                    scores[t] = dot * scale;
                    mx = mx.max(scores[t]);
                }
                let mut sum = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    sum += *sc;
                }
                let mut out = vec![0.0f32; d];
                for t in 0..seq {
                    let p = scores[t] / sum;
                    for j in 0..d {
                        out[j] += p * v[(t * n_kv + kvh) * d + j];
                    }
                }
                out
            };
            let mut ref_out = vec![0.0f32; h];
            for qh in 0..n_q {
                let ho = attn_head(qh, qh / native_ratio);
                for o in 0..h {
                    for j in 0..d {
                        ref_out[o] += wo[o * (n_q * d) + qh * d + j] * ho[j];
                    }
                }
            }
            let mut tp3_out = vec![0.0f32; h];
            let mut covered_q = 0usize;
            for rank in 0..3 {
                let sh = split_gqa_uneven(n_q, n_kv, rank, 3);
                assert_eq!(sh.q_start, covered_q);
                assert_eq!(sh.q_count, sh.kv_count * sh.gqa_ratio);
                covered_q += sh.q_count;
                for lq in 0..sh.q_count {
                    let lkvh = lq / sh.gqa_ratio;
                    let ho = attn_head(sh.q_start + lq, sh.kv_start + lkvh);
                    for o in 0..h {
                        for j in 0..d {
                            tp3_out[o] += wo[o * (n_q * d) + (sh.q_start + lq) * d + j] * ho[j];
                        }
                    }
                }
            }
            assert_eq!(covered_q, n_q);
            let max_abs = ref_out
                .iter()
                .zip(tp3_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs < 1e-5, "{label} GQA max_abs={max_abs}");
        }

        // 2. Gated DeltaNet local_kh = local_h % h_k_loc parity (both GGUF tiled & SafeTensors grouped).
        for &(label, h_k, h_v) in &[
            ("Qwen3.5-0.8B", 16usize, 16usize),
            ("Qwen3.5-9B", 16, 32),
            ("Qwen3.8-27B", 16, 48),
        ] {
            let ratio = h_v / h_k;
            for is_st in [false, true] {
                let mut seen_gv = vec![false; h_v];
                for rank in 0..3 {
                    let (ks, hk_loc, _, hv_loc) = split_deltanet_uneven(h_k, h_v, rank, 3);
                    assert_eq!(hv_loc, hk_loc * ratio);
                    let mut v_heads = Vec::with_capacity(hv_loc);
                    for rep in 0..ratio {
                        for lk in 0..hk_loc {
                            let gk = ks + lk;
                            let gv = if is_st { gk * ratio + rep } else { rep * h_k + gk };
                            v_heads.push(gv);
                        }
                    }
                    for (lh, &gv) in v_heads.iter().enumerate() {
                        assert!(!seen_gv[gv], "{label} is_st={is_st} duplicate gv={gv}");
                        seen_gv[gv] = true;
                        let actual_gk = if is_st { gv / ratio } else { gv % h_k };
                        let expected_gk = ks + (lh % hk_loc);
                        assert_eq!(actual_gk, expected_gk);
                    }
                }
                assert!(seen_gv.into_iter().all(|b| b));
            }
        }
    }
}
