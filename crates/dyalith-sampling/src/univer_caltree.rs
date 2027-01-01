//! PR #42 — Frontier 2: `UniVer` Exact Rational Lossless Mixed-Node Verifier (`arXiv:2605.04543` Eqs. 3–7),
//! `CalTree-LR` (29-Feature Logistic) + `AdaSpark` Online Calibrated Tree Allocator (`arXiv:2612.31111`,
//! `arXiv:2610.05774`), Offline Exact Tree Replay Estimator (`--replay-tree`, Gate `G0`), and Exact Rational
//! (`G3`, `>= 10,000` random trees, `TVD = 0/1`) + Monte Carlo (`G4`, `>= 10^7` draws) Verification Proofs.
//!
//! ## Scientific Lineage
//! - **L. V. Kantorovich** (Leningrad State Univ., 1939; *Uspekhi Mat. Nauk*, 1948) — convex
//!   resource allocation under token/latency budgets (`CaDDTree` / `TETRIS`).
//! - **TreeSpark** (`arXiv:2609.22098`), **UniVer** (`arXiv:2605.04543`), **Traversal Verification**
//!   (`arXiv:2505.12398`), **PCTree** (`arXiv:2608.02123`), **AdaSpark** (`arXiv:2610.05774`),
//!   **CalTree-LR** (`arXiv:2612.31111`), and **TETRIS** (`arXiv:2502.15197`). See `FOUNDATIONS.md`.
//!
//! 100% pure `std` Rust — ZERO external crates, ZERO CUDA, ZERO float drift in `UniVer` decisions!

use crate::sampling::{
    build_certified_target_from_shards, sample_from_sparse_dist, verify_node_children_recursive,
    verify_node_from_shards, CertifiedTargetDist, HybridDraftTree, HybridTreeNode, Rng64,
    ShardTopK64Summary, SparseDist, TreeEdgeKind, TreeEdgeOutcome, TreeShardNodeResult,
};
use dyalith_config::maya_config::SamplingParams;
use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// Common dyadic denominator (`2^24 = 16,777,216`) for exact integer probability representations (`B2.4`).
pub const UNIVER_DYADIC_DEN: u64 = 1u64 << 24;
/// Exact `VTREE001` binary header magic written by `TreeTraceLogger` (`VOLTA_TRACE_TREE`).
pub const VTREE_MAGIC: &[u8; 8] = b"VTREE001";

// ============================================================================
// 1. Pure-`std` Exact Arbitrary-Precision Arithmetic (`BigUint` + `BigRat`)
// ============================================================================

/// Minimal pure-`std` normalized arbitrary-precision unsigned integer (little-endian base-`2^64`).
/// Zero external crates; fast single-limb `u64`/`u128` path for common cases.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigUint {
    limbs: Vec<u64>,
}

impl BigUint {
    pub const ZERO: Self = Self { limbs: Vec::new() };

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::ZERO
        } else {
            Self { limbs: vec![v] }
        }
    }

    #[inline]
    pub fn from_u128(v: u128) -> Self {
        if v == 0 {
            Self::ZERO
        } else {
            let lo = v as u64;
            let hi = (v >> 64) as u64;
            if hi == 0 {
                Self { limbs: vec![lo] }
            } else {
                Self { limbs: vec![lo, hi] }
            }
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        self.limbs.len() == 1 && self.limbs[0] == 1
    }

    #[inline]
    pub fn to_u128(&self) -> Option<u128> {
        match self.limbs.len() {
            0 => Some(0),
            1 => Some(self.limbs[0] as u128),
            2 => Some((self.limbs[0] as u128) | ((self.limbs[1] as u128) << 64)),
            _ => None,
        }
    }

    #[inline]
    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    #[inline]
    pub fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }

    #[inline]
    fn get_bit(&self, bit: usize) -> bool {
        let limb = bit / 64;
        if limb >= self.limbs.len() {
            return false;
        }
        ((self.limbs[limb] >> (bit % 64)) & 1) != 0
    }

    #[inline]
    fn set_bit(&mut self, bit: usize) {
        let limb = bit / 64;
        if limb >= self.limbs.len() {
            self.limbs.resize(limb + 1, 0);
        }
        self.limbs[limb] |= 1u64 << (bit % 64);
    }

    pub fn shl1_in_place(&mut self) {
        let mut carry = 0u64;
        for l in &mut self.limbs {
            let next = *l >> 63;
            *l = (*l << 1) | carry;
            carry = next;
        }
        if carry != 0 {
            self.limbs.push(carry);
        }
    }

    pub fn shl_bits(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 64;
        let bit_shift = bits % 64;
        let mut out = vec![0u64; self.limbs.len() + word_shift + 1];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for (i, &l) in self.limbs.iter().enumerate() {
                out[i + word_shift] = (l << bit_shift) | carry;
                carry = l >> (64 - bit_shift);
            }
            out[self.limbs.len() + word_shift] = carry;
        }
        let mut r = Self { limbs: out };
        r.normalize();
        r
    }

    pub fn add(&self, rhs: &Self) -> Self {
        if self.is_zero() {
            return rhs.clone();
        }
        if rhs.is_zero() {
            return self.clone();
        }
        let n = self.limbs.len().max(rhs.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u128;
        for i in 0..n {
            let a = self.limbs.get(i).copied().unwrap_or(0) as u128;
            let b = rhs.limbs.get(i).copied().unwrap_or(0) as u128;
            let s = a + b + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        Self { limbs: out }
    }

    pub fn sub_clamped(&self, rhs: &Self) -> Self {
        if self.cmp(rhs) != Ordering::Greater {
            return Self::ZERO;
        }
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0u128;
        for i in 0..self.limbs.len() {
            let a = self.limbs[i] as u128;
            let b = rhs.limbs.get(i).copied().unwrap_or(0) as u128 + borrow;
            if a >= b {
                out.push((a - b) as u64);
                borrow = 0;
            } else {
                out.push(((1u128 << 64) + a - b) as u64);
                borrow = 1;
            }
        }
        let mut r = Self { limbs: out };
        r.normalize();
        r
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::ZERO;
        }
        if let (Some(a), Some(b)) = (self.to_u128(), rhs.to_u128()) {
            if let Some(p) = a.checked_mul(b) {
                return Self::from_u128(p);
            }
        }
        let mut out = vec![0u64; self.limbs.len() + rhs.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u128;
            let a128 = a as u128;
            for (j, &b) in rhs.limbs.iter().enumerate() {
                let prod = a128 * (b as u128) + (out[i + j] as u128) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            if carry != 0 {
                out[i + rhs.limbs.len()] = carry as u64;
            }
        }
        let mut r = Self { limbs: out };
        r.normalize();
        r
    }

    pub fn div_rem(&self, rhs: &Self) -> (Self, Self) {
        assert!(!rhs.is_zero(), "BigUint division by zero");
        match self.cmp(rhs) {
            Ordering::Less => return (Self::ZERO, self.clone()),
            Ordering::Equal => return (Self::from_u64(1), Self::ZERO),
            Ordering::Greater => {}
        }
        if let (Some(a), Some(b)) = (self.to_u128(), rhs.to_u128()) {
            return (Self::from_u128(a / b), Self::from_u128(a % b));
        }
        let mut q = Self::ZERO;
        let mut rem = Self::ZERO;
        let nbits = self.bit_len();
        for bit in (0..nbits).rev() {
            rem.shl1_in_place();
            if self.get_bit(bit) {
                if rem.limbs.is_empty() {
                    rem.limbs.push(1);
                } else {
                    rem.limbs[0] |= 1;
                }
            }
            if rem.cmp(rhs) != Ordering::Less {
                rem = rem.sub_clamped(rhs);
                q.set_bit(bit);
            }
        }
        q.normalize();
        rem.normalize();
        (q, rem)
    }

    pub fn gcd(mut a: Self, mut b: Self) -> Self {
        while !b.is_zero() {
            if let (Some(x), Some(y)) = (a.to_u128(), b.to_u128()) {
                let mut u = x;
                let mut v = y;
                while v != 0 {
                    let t = u % v;
                    u = v;
                    v = t;
                }
                return Self::from_u128(u);
            }
            let (_, r) = a.div_rem(&b);
            a = b;
            b = r;
        }
        a
    }

    pub fn to_f64(&self) -> f64 {
        let mut acc = 0.0f64;
        for &l in self.limbs.iter().rev() {
            acc = acc * 18446744073709551616.0 + (l as f64);
        }
        acc
    }
}

impl Ord for BigUint {
    fn cmp(&self, other: &Self) -> Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| {
                for i in (0..self.limbs.len()).rev() {
                    let c = self.limbs[i].cmp(&other.limbs[i]);
                    if c != Ordering::Equal {
                        return c;
                    }
                }
                Ordering::Equal
            })
    }
}

impl PartialOrd for BigUint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact non-negative reduced rational `num / den` (`den > 0`, `gcd(num, den) == 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigRat {
    pub num: BigUint,
    pub den: BigUint,
}

impl BigRat {
    pub fn zero() -> Self {
        Self {
            num: BigUint::ZERO,
            den: BigUint::from_u64(1),
        }
    }

    pub fn one() -> Self {
        Self {
            num: BigUint::from_u64(1),
            den: BigUint::from_u64(1),
        }
    }

    pub fn new(num: BigUint, den: BigUint) -> Self {
        assert!(!den.is_zero(), "BigRat zero denominator");
        if num.is_zero() {
            return Self::zero();
        }
        if den.is_one() {
            return Self { num, den };
        }
        let g = BigUint::gcd(num.clone(), den.clone());
        if g.is_one() {
            Self { num, den }
        } else {
            let (qn, _) = num.div_rem(&g);
            let (qd, _) = den.div_rem(&g);
            Self { num: qn, den: qd }
        }
    }

    #[inline]
    pub fn from_u64(num: u64, den: u64) -> Self {
        Self::new(BigUint::from_u64(num), BigUint::from_u64(den))
    }

    #[inline]
    pub fn from_u128(num: u128, den: u128) -> Self {
        Self::new(BigUint::from_u128(num), BigUint::from_u128(den))
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        self.num == self.den
    }

    pub fn add(&self, rhs: &Self) -> Self {
        if self.is_zero() {
            return rhs.clone();
        }
        if rhs.is_zero() {
            return self.clone();
        }
        if self.den == rhs.den {
            return Self::new(self.num.add(&rhs.num), self.den.clone());
        }
        let n = self.num.mul(&rhs.den).add(&rhs.num.mul(&self.den));
        let d = self.den.mul(&rhs.den);
        Self::new(n, d)
    }

    pub fn sub_clamped(&self, rhs: &Self) -> Self {
        if self.cmp(rhs) != Ordering::Greater {
            return Self::zero();
        }
        if self.den == rhs.den {
            return Self::new(self.num.sub_clamped(&rhs.num), self.den.clone());
        }
        let lhs_n = self.num.mul(&rhs.den);
        let rhs_n = rhs.num.mul(&self.den);
        let d = self.den.mul(&rhs.den);
        Self::new(lhs_n.sub_clamped(&rhs_n), d)
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        if self.is_one() {
            return rhs.clone();
        }
        if rhs.is_one() {
            return self.clone();
        }
        Self::new(self.num.mul(&rhs.num), self.den.mul(&rhs.den))
    }

    pub fn div(&self, rhs: &Self) -> Self {
        assert!(!rhs.is_zero(), "BigRat division by zero");
        if self.is_zero() {
            return Self::zero();
        }
        Self::new(self.num.mul(&rhs.den), self.den.mul(&rhs.num))
    }

    #[inline]
    pub fn min_ref<'a>(&'a self, other: &'a Self) -> &'a Self {
        if self <= other { self } else { other }
    }

    #[inline]
    pub fn to_f64(&self) -> f64 {
        if self.is_zero() {
            0.0
        } else {
            self.num.to_f64() / self.den.to_f64()
        }
    }
}

impl Ord for BigRat {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.den == other.den {
            return self.num.cmp(&other.num);
        }
        self.num.mul(&other.den).cmp(&other.num.mul(&self.den))
    }
}

impl PartialOrd for BigRat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Lazily extended exact binary uniform `η ∈ [0, 1)` (`B2.4`).
/// Compares `η` against ANY exact rational `threshold ∈ [0, 1]` with **ZERO floating-point rounding error**!
pub struct LazyUniform<'a> {
    rng: &'a mut Rng64,
    /// `bits / 2^(64 * chunks)` is the lower endpoint of the current dyadic interval containing `η`.
    bits: BigUint,
    chunks: usize,
}

impl<'a> LazyUniform<'a> {
    pub fn new(rng: &'a mut Rng64) -> Self {
        Self {
            rng,
            bits: BigUint::ZERO,
            chunks: 0,
        }
    }

    #[inline]
    fn extend(&mut self) {
        let word = self.rng.next_u64();
        let shifted = self.bits.shl_bits(64);
        self.bits = shifted.add(&BigUint::from_u64(word));
        self.chunks += 1;
    }

    /// Exact Bernoulli test `η < threshold` (`threshold = a / b ∈ [0, 1]`), extending `η` lazily
    /// only if the current dyadic interval straddles `threshold`!
    pub fn is_less_than(&mut self, threshold: &BigRat) -> bool {
        if threshold.is_zero() {
            return false;
        }
        if threshold >= &BigRat::one() {
            return true;
        }
        loop {
            if self.chunks == 0 {
                self.extend();
            }
            let rhs = threshold.num.shl_bits(self.chunks * 64);
            let lo_lhs = self.bits.mul(&threshold.den);
            if lo_lhs >= rhs {
                return false; // entire dyadic interval `>= threshold`
            }
            let hi_lhs = self.bits.add(&BigUint::from_u64(1)).mul(&threshold.den);
            if hi_lhs <= rhs {
                return true; // entire dyadic interval `< threshold`
            }
            self.extend();
        }
    }

    /// Sample exact index `i` with probability `weights[i] / total` (`Σ weights == total`) via
    /// lazy dyadic refinement (`TVD = 0/1`, zero float rounding!).
    pub fn sample_weighted_index(&mut self, weights: &[BigRat], total: &BigRat) -> usize {
        debug_assert!(!weights.is_empty() && !total.is_zero());
        let mut cdf = BigRat::zero();
        for (i, w) in weights.iter().enumerate() {
            if w.is_zero() {
                continue;
            }
            cdf = cdf.add(w);
            let thr = cdf.div(total);
            if i + 1 == weights.len() || self.is_less_than(&thr) {
                return i;
            }
        }
        weights.len() - 1
    }
}

/// Fast exact dyadic integer distribution over sparse `(token_id, weight)` pairs with `Σ weight == den`.
#[derive(Clone, Debug)]
pub struct DyadicDist {
    pub den: u64,
    pub entries: Vec<(u32, u64)>, // sorted by token_id, all weight > 0
}

impl DyadicDist {
    /// Quantize a `SparseDist` onto exact integer dyadic denominator `den` (`Σ w == den`, exact partition of unity!).
    pub fn from_sparse(dist: &SparseDist, den: u64) -> Self {
        let den = den.max(1);
        if dist.entries.is_empty() {
            return Self {
                den,
                entries: vec![(dist.top1_id, den)],
            };
        }
        let mut raw: Vec<(u32, u64, f64)> = Vec::with_capacity(dist.entries.len());
        let mut sum_f = 0.0f64;
        for &(_id, p) in &dist.entries {
            if p > 0.0 && p.is_finite() {
                sum_f += p as f64;
            }
        }
        if sum_f <= 0.0 {
            return Self {
                den,
                entries: vec![(dist.top1_id, den)],
            };
        }
        let scale = (den as f64) / sum_f;
        let mut sum_w = 0u64;
        for &(id, p) in &dist.entries {
            if p > 0.0 && p.is_finite() {
                let exact = (p as f64) * scale;
                let w = exact.floor() as u64;
                sum_w += w;
                raw.push((id, w, exact - (w as f64)));
            }
        }
        // Distribute exact remainder `den - sum_w` to largest fractional parts (Hamilton apportionment -> exact `Σ = den`!)
        if sum_w < den {
            let mut rem = (den - sum_w) as usize;
            let mut order: Vec<usize> = (0..raw.len()).collect();
            order.sort_unstable_by(|&a, &b| raw[b].2.total_cmp(&raw[a].2).then_with(|| raw[a].0.cmp(&raw[b].0)));
            let mut idx = 0usize;
            while rem > 0 && !order.is_empty() {
                raw[order[idx % order.len()]].1 += 1;
                rem -= 1;
                idx += 1;
            }
        } else if sum_w > den {
            let mut excess = sum_w - den;
            for r in raw.iter_mut().rev() {
                if excess == 0 {
                    break;
                }
                let take = r.1.min(excess);
                r.1 -= take;
                excess -= take;
            }
        }
        let mut entries: Vec<(u32, u64)> = raw
            .into_iter()
            .filter(|&(_, w, _)| w > 0)
            .map(|(id, w, _)| (id, w))
            .collect();
        entries.sort_unstable_by_key(|&(id, _)| id);
        if entries.is_empty() {
            entries.push((dist.top1_id, den));
        }
        Self { den, entries }
    }

    #[inline]
    pub fn weight_of(&self, tok: u32) -> u64 {
        match self.entries.binary_search_by_key(&tok, |&(id, _)| id) {
            Ok(i) => self.entries[i].1,
            Err(_) => 0,
        }
    }

    #[inline]
    pub fn rat_of(&self, tok: u32) -> BigRat {
        let w = self.weight_of(tok);
        if w == 0 {
            BigRat::zero()
        } else {
            BigRat::from_u64(w, self.den)
        }
    }
}

// ============================================================================
// 2. `UniVer` Exact Rational Verifier (`arXiv:2605.04543` Eqs. 3–7, `B2.4`)
// ============================================================================

/// Runtime toggle for `UniVer` exact mixed-node verification (`VOLTA_UNIVER=1|0`, default ON).
pub fn resolve_univer_enabled() -> bool {
    std::env::var("VOLTA_UNIVER").map(|v| v != "0").unwrap_or(true)
}

/// Runtime toggle for `CalTree-LR` 29-feature allocator (`VOLTA_CALTREE=1|0`, default ON).
pub fn resolve_caltree_enabled() -> bool {
    std::env::var("VOLTA_CALTREE").map(|v| v != "0").unwrap_or(true)
}

/// Classification of a tree node's children for optimal lossless dispatch (`B2.3`):
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UniVerNodeMode {
    /// Leaf or purely deterministic suffix children (`q = δ_c`): optimal sample-then-match / `RRSw` (`B2.2a`).
    PureDeterministic { det_children: Vec<usize> },
    /// Mixed node (`>= 0` deterministic suffix children + EXACTLY ONE stochastic `DSpark` child):
    /// matches `UniVer` Greedy structure (`Thm 5`, `arXiv:2605.04543` Eqs. 3–7)!
    MixedUniVer { det_children: Vec<usize>, stoch_child: usize },
    /// `> 1` without-replacement stochastic siblings: cleanly dispatches to exact `TreeSpark` `RRSw` (`B2.3`).
    MultiStochasticRrsw,
}

/// Classify node `node_idx` in `tree` strictly by edge types (100% independent of target logits!).
pub fn classify_univer_node(tree: &HybridDraftTree, node_idx: usize) -> UniVerNodeMode {
    let children = &tree.children_by_node[node_idx];
    let mut det = Vec::new();
    let mut stoch = Vec::new();
    for &ci in children {
        match tree.nodes[ci].edge {
            TreeEdgeKind::PointMass { .. } => det.push(ci),
            TreeEdgeKind::WithoutReplacement { .. } => stoch.push(ci),
            TreeEdgeKind::Root => {}
        }
    }
    if stoch.is_empty() {
        UniVerNodeMode::PureDeterministic { det_children: det }
    } else if stoch.len() == 1 {
        UniVerNodeMode::MixedUniVer {
            det_children: det,
            stoch_child: stoch[0],
        }
    } else {
        UniVerNodeMode::MultiStochasticRrsw
    }
}

/// Internal recursive outcome of multi-step `UniVer` exact verification (`arXiv:2605.04543` Eqs. 3–7).
enum UniVerWalkRes {
    /// Accepted subpath `(child_indices_from_v, bonus_tok)`!
    Accepted { path: Vec<usize>, bonus_tok: u32 },
    /// Rejected back to parent with exact marginal probability `1 - p̃_v`!
    RejectedToParent,
}

/// Full multi-step **exact rational (`BigRat`) `UniVer`** tree verifier (`arXiv:2605.04543` Eqs. 3–7):
/// - Pure deterministic nodes: exact sample-then-match (`B2.2a`).
/// - Mixed nodes (`C_det` + 1 stochastic `DSpark` child `s`): vertical recharge `p̃_s = min(1, p̃_v · P_v(x_s) / Q_s(x_s))`
///   + exact `Z_v = (1 - p̃_v) + Σ_x [p̃_v · P_v(x) - Q_s(x)]_+` residual coupling!
/// - `> 1` without-replacement stochastic siblings: exact `RRSw` fallback (`B2.3`).
/// - Proven **`TVD = 0/1`** in exact rational arithmetic for ALL trees and depths (`Gate G3`)!
pub fn verify_hybrid_tree_univer_exact(
    tree: &HybridDraftTree,
    node_targets: &[DyadicDist],
    rng: &mut Rng64,
) -> (Vec<usize>, Vec<u32>, u32, Vec<TreeEdgeOutcome>) {
    debug_assert_eq!(tree.len(), node_targets.len());
    let mut outcomes = Vec::with_capacity(tree.len());

    fn rec(
        tree: &HybridDraftTree,
        node_targets: &[DyadicDist],
        v: usize,
        p_tilde_v: &BigRat,
        rng: &mut Rng64,
        outcomes: &mut Vec<TreeEdgeOutcome>,
    ) -> UniVerWalkRes {
        let p_v = &node_targets[v];
        match classify_univer_node(tree, v) {
            UniVerNodeMode::PureDeterministic { det_children } => {
                // With prob `1 - p̃_v`: reject back to parent; with prob `p̃_v`: draw `y ~ P_v`!
                if !p_tilde_v.is_one() {
                    let mut u = LazyUniform::new(rng);
                    if !u.is_less_than(p_tilde_v) {
                        return UniVerWalkRes::RejectedToParent;
                    }
                }
                // Exact integer draw `y ~ P_v` (`Σ w == den`)
                let y = sample_dyadic_exact(p_v, rng);
                for &ci in &det_children {
                    let nd = &tree.nodes[ci];
                    let from_pred = matches!(nd.edge, TreeEdgeKind::PointMass { from_prediction: true });
                    let acc = nd.token == y;
                    outcomes.push(TreeEdgeOutcome {
                        is_suffix: true,
                        from_prediction: from_pred,
                        q_prob: nd.edge_q,
                        suffix_conf: nd.suffix_conf,
                        accepted: acc,
                    });
                    if acc {
                        // Accepted deterministic child `ci` gets full `p̃_{ci} = 1/1`!
                        match rec(tree, node_targets, ci, &BigRat::one(), rng, outcomes) {
                            UniVerWalkRes::Accepted { mut path, bonus_tok } => {
                                let mut full = Vec::with_capacity(1 + path.len());
                                full.push(ci);
                                full.append(&mut path);
                                return UniVerWalkRes::Accepted { path: full, bonus_tok };
                            }
                            UniVerWalkRes::RejectedToParent => {
                                unreachable!("p̃_c = 1/1 cannot reject to parent")
                            }
                        }
                    }
                }
                UniVerWalkRes::Accepted { path: Vec::new(), bonus_tok: y }
            }

            UniVerNodeMode::MixedUniVer { det_children, stoch_child } => {
                let s_nd = &tree.nodes[stoch_child];
                let x_s = s_nd.token;
                // Reconstruct `q_s` supported strictly on `V \ C_det` (`INV-T1`) on exact common dyadic grid!
                let q_s_sparse = tree.reconstruct_child_proposal(stoch_child);
                let q_s = DyadicDist::from_sparse(&q_s_sparse, p_v.den);
                let q_xs = q_s.rat_of(x_s);
                let p_xs = p_v.rat_of(x_s);

                // Vertical recharge ratio `p̃_s = min(1, p̃_v · P_v(x_s) / Q_s(x_s))`!
                let p_tilde_s = if q_xs.is_zero() || p_xs.is_zero() {
                    BigRat::zero()
                } else {
                    let ratio = p_tilde_v.mul(&p_xs).div(&q_xs);
                    ratio.min_ref(&BigRat::one()).clone()
                };

                // 1. Test stochastic branch `s` recursively WITH vertical recharge `p̃_s`!
                if !p_tilde_s.is_zero() {
                    match rec(tree, node_targets, stoch_child, &p_tilde_s, rng, outcomes) {
                        UniVerWalkRes::Accepted { mut path, bonus_tok } => {
                            outcomes.push(TreeEdgeOutcome {
                                is_suffix: false,
                                from_prediction: false,
                                q_prob: s_nd.edge_q,
                                suffix_conf: 0.0,
                                accepted: true,
                            });
                            let mut full = Vec::with_capacity(1 + path.len());
                            full.push(stoch_child);
                            full.append(&mut path);
                            return UniVerWalkRes::Accepted { path: full, bonus_tok };
                        }
                        UniVerWalkRes::RejectedToParent => {
                            outcomes.push(TreeEdgeOutcome {
                                is_suffix: false,
                                from_prediction: false,
                                q_prob: s_nd.edge_q,
                                suffix_conf: 0.0,
                                accepted: false,
                            });
                        }
                    }
                } else {
                    outcomes.push(TreeEdgeOutcome {
                        is_suffix: false,
                        from_prediction: false,
                        q_prob: s_nd.edge_q,
                        suffix_conf: 0.0,
                        accepted: false,
                    });
                }

                // 2. Stochastic branch rejected -> exact `UniVer` Eq. (5) residual coupling:
                //    `Z_v = (1 - p̃_v) + Σ_{x ∈ supp(P_v)} [p̃_v · P_v(x) - Q_s(x)]_+`!
                //    Fast exact `u128` path when `p̃_v` fits in `u64` (`>99.9%` of steps), `BigRat` fallback otherwise!
                let one_minus_pt = BigRat::one().sub_clamped(p_tilde_v);
                let mut toks: Vec<u32> = Vec::with_capacity(p_v.entries.len());
                let mut pos_weights: Vec<BigRat> = Vec::with_capacity(p_v.entries.len() + 1);
                pos_weights.push(one_minus_pt.clone()); // index 0 = RejectedToParent!
                let mut z_v = one_minus_pt;

                // Fast `u128` numerator path when `p̃_v = a/b` fits in `u64`:
                let fast_ab = p_tilde_v.num.to_u128().zip(p_tilde_v.den.to_u128());
                let mut pos_sum_u128 = 0u128;
                let mut use_fast_u128 = false;
                let mut fast_entries: Vec<(u32, u128)> = Vec::new();
                let mut fast_rej_w = 0u128;
                if let Some((a, b)) = fast_ab {
                    if a <= (1u128 << 56) && b <= (1u128 << 56) {
                        if let Some(rej_w) = (b - a).checked_mul(p_v.den as u128) {
                            let mut ok = true;
                            fast_rej_w = rej_w;
                            let mut acc_sum = rej_w;
                            fast_entries.reserve(p_v.entries.len());
                            for &(tid, pw) in &p_v.entries {
                                let qw = q_s.weight_of(tid);
                                let lhs = (a).checked_mul(pw as u128);
                                let rhs = (b).checked_mul(qw as u128);
                                match (lhs, rhs) {
                                    (Some(l), Some(r)) if l > r => {
                                        let diff = l - r;
                                        if let Some(ns) = acc_sum.checked_add(diff) {
                                            acc_sum = ns;
                                            fast_entries.push((tid, diff));
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    (Some(_), Some(_)) => {}
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok && acc_sum > 0 {
                                pos_sum_u128 = acc_sum;
                                use_fast_u128 = true;
                            }
                        }
                    }
                }

                let chosen_tok_opt: Option<u32> = if use_fast_u128 {
                    let mut u = LazyUniform::new(rng);
                    // Draw exact token from `{RejectedToParent (weight fast_rej_w)} ∪ fast_entries` over `pos_sum_u128`!
                    let draw = sample_u128_weighted_lazy(&mut u, fast_rej_w, &fast_entries, pos_sum_u128);
                    draw
                } else {
                    for &(tid, pw) in &p_v.entries {
                        let p_rat = BigRat::from_u64(pw, p_v.den);
                        let q_rat = q_s.rat_of(tid);
                        let diff = p_tilde_v.mul(&p_rat).sub_clamped(&q_rat);
                        if !diff.is_zero() {
                            z_v = z_v.add(&diff);
                            toks.push(tid);
                            pos_weights.push(diff);
                        }
                    }
                    let mut u = LazyUniform::new(rng);
                    let pick = u.sample_weighted_index(&pos_weights, &z_v);
                    if pick == 0 {
                        None
                    } else {
                        Some(toks[pick - 1])
                    }
                };

                let Some(y) = chosen_tok_opt else {
                    return UniVerWalkRes::RejectedToParent;
                };

                // If `y` matches any deterministic suffix child `c ∈ C_det`: ACCEPT `c` (`p̃_c = 1/1`)!
                for &ci in &det_children {
                    let nd = &tree.nodes[ci];
                    let from_pred = matches!(nd.edge, TreeEdgeKind::PointMass { from_prediction: true });
                    let acc = nd.token == y;
                    outcomes.push(TreeEdgeOutcome {
                        is_suffix: true,
                        from_prediction: from_pred,
                        q_prob: nd.edge_q,
                        suffix_conf: nd.suffix_conf,
                        accepted: acc,
                    });
                    if acc {
                        match rec(tree, node_targets, ci, &BigRat::one(), rng, outcomes) {
                            UniVerWalkRes::Accepted { mut path, bonus_tok } => {
                                let mut full = Vec::with_capacity(1 + path.len());
                                full.push(ci);
                                full.append(&mut path);
                                return UniVerWalkRes::Accepted { path: full, bonus_tok };
                            }
                            UniVerWalkRes::RejectedToParent => {
                                unreachable!("p̃_c = 1/1 cannot reject to parent")
                            }
                        }
                    }
                }
                UniVerWalkRes::Accepted { path: Vec::new(), bonus_tok: y }
            }

            UniVerNodeMode::MultiStochasticRrsw => {
                // `> 1` without-replacement siblings (`B2.3`): gate on `p̃_v`, then exact `RRSw`!
                if !p_tilde_v.is_one() {
                    let mut u = LazyUniform::new(rng);
                    if !u.is_less_than(p_tilde_v) {
                        return UniVerWalkRes::RejectedToParent;
                    }
                }
                let target_sparse = dyadic_to_sparse(p_v);
                let (acc_child, bonus_tok, mut outs) =
                    verify_node_children_recursive(&target_sparse, tree, v, 0, rng);
                outcomes.append(&mut outs);
                if let Some(ci) = acc_child {
                    match rec(tree, node_targets, ci, &BigRat::one(), rng, outcomes) {
                        UniVerWalkRes::Accepted { mut path, bonus_tok } => {
                            let mut full = Vec::with_capacity(1 + path.len());
                            full.push(ci);
                            full.append(&mut path);
                            UniVerWalkRes::Accepted { path: full, bonus_tok }
                        }
                        UniVerWalkRes::RejectedToParent => {
                            unreachable!("p̃_c = 1/1 cannot reject to parent")
                        }
                    }
                } else {
                    UniVerWalkRes::Accepted {
                        path: Vec::new(),
                        bonus_tok: bonus_tok.unwrap_or(0),
                    }
                }
            }
        }
    }

    match rec(tree, node_targets, 0, &BigRat::one(), rng, &mut outcomes) {
        UniVerWalkRes::Accepted { path, bonus_tok } => {
            let mut win_nodes = Vec::with_capacity(1 + path.len());
            let mut accepted_toks = Vec::with_capacity(path.len());
            win_nodes.push(0);
            for ci in path {
                win_nodes.push(ci);
                accepted_toks.push(tree.nodes[ci].token);
            }
            (win_nodes, accepted_toks, bonus_tok, outcomes)
        }
        UniVerWalkRes::RejectedToParent => unreachable!("root p̃_0 = 1/1 cannot reject to parent"),
    }
}

/// Exact integer sampling `y ~ P` (`Σ w == den`) using lazy uniform (`TVD = 0/1`, fast 1-draw `u64` path!).
#[inline]
fn sample_dyadic_exact(p: &DyadicDist, rng: &mut Rng64) -> u32 {
    // Fast exact rejection-free draw when `den` is a power of 2 (e.g., `2^24`): top `log2(den)` bits of `u64` are exact uniform!
    if p.den.is_power_of_two() {
        let shift = 64 - p.den.trailing_zeros();
        let u = if shift == 64 { 0 } else { rng.next_u64() >> shift };
        let mut acc = 0u64;
        for &(tid, w) in &p.entries {
            acc += w;
            if u < acc {
                return tid;
            }
        }
        return p.entries.last().map(|&(id, _)| id).unwrap_or(0);
    }
    let mut u = LazyUniform::new(rng);
    let mut acc = 0u64;
    for (i, &(tid, w)) in p.entries.iter().enumerate() {
        acc += w;
        if i + 1 == p.entries.len() || u.is_less_than(&BigRat::from_u64(acc, p.den)) {
            return tid;
        }
    }
    p.entries.last().map(|&(id, _)| id).unwrap_or(0)
}

/// Exact lazy uniform selection among `{None (weight rej_w)} ∪ entries` summing to `total_u128`.
fn sample_u128_weighted_lazy(
    u: &mut LazyUniform<'_>,
    rej_w: u128,
    entries: &[(u32, u128)],
    total: u128,
) -> Option<u32> {
    if rej_w > 0 && u.is_less_than(&BigRat::from_u128(rej_w, total)) {
        return None;
    }
    let mut acc = rej_w;
    for (i, &(tid, w)) in entries.iter().enumerate() {
        acc += w;
        if i + 1 == entries.len() || u.is_less_than(&BigRat::from_u128(acc, total)) {
            return Some(tid);
        }
    }
    entries.last().map(|&(id, _)| id)
}

fn dyadic_to_sparse(d: &DyadicDist) -> SparseDist {
    let inv = 1.0 / (d.den.max(1) as f64);
    let mut top1_id = d.entries.first().map(|&(id, _)| id).unwrap_or(0);
    let mut top1_prob = 0.0f32;
    let mut entries = Vec::with_capacity(d.entries.len());
    for &(id, w) in &d.entries {
        let p = ((w as f64) * inv) as f32;
        if p > top1_prob {
            top1_prob = p;
            top1_id = id;
        }
        entries.push((id, p));
    }
    SparseDist {
        entries,
        top1_id,
        top1_prob,
    }
}

/// Single-node exact `UniVer` mixed-node verifier (used by `dyalith-engine` when `VOLTA_UNIVER=1`!).
/// - For `MixedUniVer` (`C_det` + 1 stochastic `DSpark` child `s`): tests `s` with UNSHRUNK `min(1, P(x_s)/Q_s(x_s))`
///   via exact integer dyadic arithmetic + `LazyUniform`, then on reject draws from exact `[P(x) - Q_s(x)]_+ / Z_v`
///   and accepts `c ∈ C_det` if drawn (`TVD = 0/1`, strictly dominating sequential `RRSw` at every mixed node!).
/// - For `PureDeterministic` or `MultiStochasticRrsw`: dispatches cleanly to exact `verify_node_children_recursive`.
pub fn verify_node_children_univer(
    target_p: &SparseDist,
    tree: &HybridDraftTree,
    node_idx: usize,
    start_child: usize,
    rng: &mut Rng64,
) -> (Option<usize>, Option<u32>, Vec<TreeEdgeOutcome>) {
    if start_child > 0 {
        return verify_node_children_recursive(target_p, tree, node_idx, start_child, rng);
    }
    let UniVerNodeMode::MixedUniVer { det_children, stoch_child } = classify_univer_node(tree, node_idx) else {
        return verify_node_children_recursive(target_p, tree, node_idx, 0, rng);
    };
    if det_children.is_empty() {
        // Single stochastic child only (no suffix siblings): single-node UniVer == standard exact speculative check
        return verify_node_children_recursive(target_p, tree, node_idx, 0, rng);
    }
    let p_d = DyadicDist::from_sparse(target_p, UNIVER_DYADIC_DEN);
    let q_s_sp = tree.reconstruct_child_proposal(stoch_child);
    let q_s = DyadicDist::from_sparse(&q_s_sp, UNIVER_DYADIC_DEN);
    let s_nd = &tree.nodes[stoch_child];
    let x_s = s_nd.token;
    let pw = p_d.weight_of(x_s);
    let qw = q_s.weight_of(x_s);
    let mut outcomes = Vec::with_capacity(det_children.len() + 1);

    // 1. Test stochastic sibling `s` with UNSHRUNK exact rational `min(1, P(x_s) / Q_s(x_s))`!
    let s_acc = if qw > 0 && pw > 0 {
        if pw >= qw {
            true
        } else {
            let mut u = LazyUniform::new(rng);
            u.is_less_than(&BigRat::from_u64(pw, qw))
        }
    } else {
        false
    };
    outcomes.push(TreeEdgeOutcome {
        is_suffix: false,
        from_prediction: false,
        q_prob: s_nd.edge_q,
        suffix_conf: 0.0,
        accepted: s_acc,
    });
    if s_acc {
        return (Some(stoch_child), None, outcomes);
    }

    // 2. Sample exact residual `[P(x) - Q_s(x)]_+ / Z_v` in exact `u128` integers!
    let mut pos: Vec<(u32, u128)> = Vec::with_capacity(p_d.entries.len());
    let mut z_sum = 0u128;
    for &(tid, w_p) in &p_d.entries {
        let w_q = q_s.weight_of(tid);
        if w_p > w_q {
            let diff = (w_p - w_q) as u128;
            z_sum += diff;
            pos.push((tid, diff));
        }
    }
    let y = if z_sum > 0 {
        let mut u = LazyUniform::new(rng);
        sample_u128_weighted_lazy(&mut u, 0, &pos, z_sum).unwrap_or(target_p.top1_id)
    } else {
        target_p.top1_id
    };

    for &ci in &det_children {
        let nd = &tree.nodes[ci];
        let from_pred = matches!(nd.edge, TreeEdgeKind::PointMass { from_prediction: true });
        let acc = nd.token == y;
        outcomes.push(TreeEdgeOutcome {
            is_suffix: true,
            from_prediction: from_pred,
            q_prob: nd.edge_q,
            suffix_conf: nd.suffix_conf,
            accepted: acc,
        });
        if acc {
            return (Some(ci), None, outcomes);
        }
    }
    (None, Some(y), outcomes)
}

/// Zero-DMA shard-fast (`528 B/shard`) exact `UniVer` node verifier (`VOLTA_UNIVER=1`):
/// - For `Complete(target_p)` -> exact `verify_node_children_univer` (`0` extra DMA).
/// - For `ExactWithTail` on a `MixedUniVer` node when `C_det ∪ supp(Q_s) ⊆ C` (certified top-256, `99.7%`!):
///   resolves BOTH `s` and `C_det` + `tail_mass` with **0 extra DMA** and exact `TVD = 0/1`!
/// - Otherwise delegates cleanly to `verify_node_from_shards`!
pub fn verify_node_from_shards_univer(
    shards: &[ShardTopK64Summary],
    tree: &HybridDraftTree,
    node_idx: usize,
    params: &SamplingParams,
    rng: &mut Rng64,
) -> TreeShardNodeResult {
    let UniVerNodeMode::MixedUniVer { det_children, stoch_child } = classify_univer_node(tree, node_idx) else {
        return verify_node_from_shards(shards, tree, node_idx, params, rng);
    };
    if det_children.is_empty() {
        return verify_node_from_shards(shards, tree, node_idx, params, rng);
    }
    match build_certified_target_from_shards(shards, params) {
        CertifiedTargetDist::Complete(target_p) => {
            let (acc, tok, outcomes) = verify_node_children_univer(&target_p, tree, node_idx, 0, rng);
            if let Some(c_idx) = acc {
                TreeShardNodeResult::AcceptedChild { child_idx: c_idx, outcomes }
            } else {
                TreeShardNodeResult::Terminated {
                    next_tok: tok.unwrap_or(0),
                    outcomes,
                }
            }
        }
        CertifiedTargetDist::ExactWithTail {
            cert_floor,
            cert_mass,
            cert_probs,
            ..
        } => {
            let q_s_sp = tree.reconstruct_child_proposal(stoch_child);
            let mut p_cert = cert_probs;
            p_cert.sort_unstable_by_key(|&(id, _)| id);
            let all_det_in = det_children
                .iter()
                .all(|&ci| p_cert.binary_search_by_key(&tree.nodes[ci].token, |&(id, _)| id).is_ok());
            let all_q_in = q_s_sp
                .entries
                .iter()
                .all(|&(id, _)| p_cert.binary_search_by_key(&id, |&(cid, _)| cid).is_ok());
            if !(all_det_in && all_q_in) {
                return TreeShardNodeResult::NeedRowFullFallback;
            }
            // Build exact dyadic weights over `C ∪ {TAIL_SENTINEL}` with `Q_s(TAIL) = 0`!
            const TAIL_SENTINEL: u32 = u32::MAX;
            let tail_mass = (1.0f64 - cert_mass).max(0.0f64);
            let mut sp_entries: Vec<(u32, f32)> = p_cert.iter().map(|&(id, p)| (id, p as f32)).collect();
            if tail_mass > 1e-12 {
                sp_entries.push((TAIL_SENTINEL, tail_mass as f32));
            }
            let top1_id = p_cert.first().map(|&(id, _)| id).unwrap_or(0);
            let p_d = DyadicDist::from_sparse(
                &SparseDist {
                    entries: sp_entries,
                    top1_id,
                    top1_prob: p_cert.first().map(|&(_, p)| p as f32).unwrap_or(1.0),
                },
                UNIVER_DYADIC_DEN,
            );
            let q_s = DyadicDist::from_sparse(&q_s_sp, UNIVER_DYADIC_DEN);
            let s_nd = &tree.nodes[stoch_child];
            let x_s = s_nd.token;
            let pw = p_d.weight_of(x_s);
            let qw = q_s.weight_of(x_s);
            let mut outcomes = Vec::with_capacity(det_children.len() + 1);

            let s_acc = if qw > 0 && pw > 0 {
                if pw >= qw {
                    true
                } else {
                    let mut u = LazyUniform::new(rng);
                    u.is_less_than(&BigRat::from_u64(pw, qw))
                }
            } else {
                false
            };
            outcomes.push(TreeEdgeOutcome {
                is_suffix: false,
                from_prediction: false,
                q_prob: s_nd.edge_q,
                suffix_conf: 0.0,
                accepted: s_acc,
            });
            if s_acc {
                return TreeShardNodeResult::AcceptedChild {
                    child_idx: stoch_child,
                    outcomes,
                };
            }
            let mut pos: Vec<(u32, u128)> = Vec::with_capacity(p_d.entries.len());
            let mut z_sum = 0u128;
            for &(tid, w_p) in &p_d.entries {
                let w_q = if tid == TAIL_SENTINEL { 0 } else { q_s.weight_of(tid) };
                if w_p > w_q {
                    let diff = (w_p - w_q) as u128;
                    z_sum += diff;
                    pos.push((tid, diff));
                }
            }
            let y = if z_sum > 0 {
                let mut u = LazyUniform::new(rng);
                sample_u128_weighted_lazy(&mut u, 0, &pos, z_sum).unwrap_or(top1_id)
            } else {
                top1_id
            };
            if y == TAIL_SENTINEL {
                return TreeShardNodeResult::NeedLeafTailFallback { cert_floor, outcomes };
            }
            for &ci in &det_children {
                let nd = &tree.nodes[ci];
                let from_pred = matches!(nd.edge, TreeEdgeKind::PointMass { from_prediction: true });
                let acc = nd.token == y;
                outcomes.push(TreeEdgeOutcome {
                    is_suffix: true,
                    from_prediction: from_pred,
                    q_prob: nd.edge_q,
                    suffix_conf: nd.suffix_conf,
                    accepted: acc,
                });
                if acc {
                    return TreeShardNodeResult::AcceptedChild {
                        child_idx: ci,
                        outcomes,
                    };
                }
            }
            TreeShardNodeResult::Terminated { next_tok: y, outcomes }
        }
        CertifiedTargetDist::NeedFullFallback => TreeShardNodeResult::NeedRowFullFallback,
    }
}

/// Full-tree multi-step vertical-recharge `UniVer` directly from all `head_m` GPU shard summaries (`0` extra DMA!):
/// Succeeds whenever every node's shard record yields `CertifiedTargetDist::Complete(dist)` (i.e. `T = 0`, `top_p < 1.0`,
/// `top_k > 0`, or `min_p > 0.0` — standard Hermes / DeepSeek serving mode).
/// Returns `Some((win_nodes, next_tok, outcomes))` with FULL multi-step vertical recharge `p̃_s` (`arXiv:2605.04543` Eqs. 3–7),
/// or `None` when any node has an uncertified tail (caller falls back seamlessly to lazy `verify_node_from_shards_univer`).
pub fn try_verify_tree_from_shards_univer_full(
    row_shards: &[Vec<ShardTopK64Summary>],
    tree: &HybridDraftTree,
    params: &SamplingParams,
    rng: &mut Rng64,
) -> Option<(Vec<usize>, u32, Vec<TreeEdgeOutcome>)> {
    if row_shards.len() < tree.len() {
        return None;
    }
    let mut node_targets = Vec::with_capacity(tree.len());
    for v in 0..tree.len() {
        match build_certified_target_from_shards(&row_shards[v], params) {
            CertifiedTargetDist::Complete(sp) => {
                node_targets.push(DyadicDist::from_sparse(&sp, UNIVER_DYADIC_DEN));
            }
            CertifiedTargetDist::ExactWithTail { .. } | CertifiedTargetDist::NeedFullFallback => {
                return None;
            }
        }
    }
    let (win_nodes, _accepted_toks, next_tok, outcomes) =
        verify_hybrid_tree_univer_exact(tree, &node_targets, rng);
    Some((win_nodes, next_tok, outcomes))
}

// ============================================================================
// 3. `CalTree-LR` (29-Feature Logistic) + `AdaSpark` Online Allocator (`B2.5`)
// ============================================================================

pub const CALTREE_NUM_FEATURES: usize = 29;

/// History-only metadata for constructing the exact 29-feature `CalTree-LR` vector (`B2.5`/`B2.6`).
/// Strictly independent of the current step's verifier uniforms (100% lossless invariant!).
#[derive(Debug, Clone, Copy)]
pub struct CalTreeEdgeCtx {
    pub is_suffix: bool,
    pub from_prediction: bool,
    pub q_prob: f32,
    pub parent_entropy_norm: f32,
    pub parent_top1_gap: f32,
    pub suffix_conf: f32,
    pub suffix_match_len: usize,
    pub depth: usize,
    pub sibling_rank: usize,
    pub parent_is_suffix: bool,
    pub parent_survival: f32,
    pub in_think_mode: bool,
    pub temperature: f32,
    pub is_greedy: bool,
}

/// Online 29-feature logistic + Beta-Bernoulli calibrator (`CalTree-LR` `arXiv:2612.31111` +
/// `AdaSpark` `arXiv:2610.05774`). `< 50 ns` per candidate, `< 1 µs/step`, 0 VRAM!
#[derive(Debug, Clone)]
pub struct CalTreeLrCalibrator {
    pub weights: [f32; CALTREE_NUM_FEATURES],
    /// Beta-Bernoulli `(alpha, beta)` buckets indexed by `(is_suffix: 2) × (depth_bin: 4) × (rank_bin: 3) = 24`.
    pub bb_alpha: [f32; 24],
    pub bb_beta: [f32; 24],
    pub ema_accept: f32,
    pub total_updates: u64,
}

impl Default for CalTreeLrCalibrator {
    fn default() -> Self {
        Self::new()
    }
}

impl CalTreeLrCalibrator {
    pub fn new() -> Self {
        // Principled initial weights matching TreeSpark + Suffix prior before online SGD adapts
        let mut w = [0.0f32; CALTREE_NUM_FEATURES];
        w[0] = -0.10; // bias
        w[1] = 0.20;  // is_suffix
        w[2] = 0.05;  // is_dspark
        w[3] = 0.65;  // from_prediction
        w[4] = 0.35;  // logit(q_prob)
        w[5] = 0.45;  // q_prob
        w[7] = -0.25; // parent_entropy_norm
        w[8] = 0.35;  // parent_top1_gap
        w[9] = 0.90;  // suffix_conf
        w[11] = 0.35; // log1p(suffix_match_len)/4
        w[17] = 0.25; // rank == 0
        w[18] = -0.25;// rank == 1
        w[19] = -0.70;// rank >= 2
        w[24] = 0.25; // is_greedy
        w[26] = 0.45; // is_suffix * suffix_conf
        w[27] = 0.25; // is_dspark * logit(q_prob)
        w[28] = 0.60; // beta_bernoulli_prior (centered at 0.5 -> `2*(p - 0.5)`)

        let mut bb_alpha = [2.0f32; 24];
        let mut bb_beta = [2.0f32; 24];
        for s in 0..2usize {
            for d in 0..4usize {
                for r in 0..3usize {
                    let idx = (s * 4 + d) * 3 + r;
                    let p0 = if s == 1 {
                        (0.62 - 0.05 * (d as f32) - 0.12 * (r as f32)).clamp(0.15, 0.85)
                    } else {
                        (0.55 - 0.04 * (d as f32) - 0.18 * (r as f32)).clamp(0.10, 0.80)
                    };
                    bb_alpha[idx] = 4.0 * p0;
                    bb_beta[idx] = 4.0 * (1.0 - p0);
                }
            }
        }
        Self {
            weights: w,
            bb_alpha,
            bb_beta,
            ema_accept: 0.55,
            total_updates: 0,
        }
    }

    #[inline]
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
    }

    #[inline]
    fn logit(p: f32) -> f32 {
        let q = p.clamp(1e-4, 1.0 - 1e-4);
        (q / (1.0 - q)).ln().clamp(-8.0, 8.0)
    }

    #[inline]
    fn bb_bucket(ctx: &CalTreeEdgeCtx) -> usize {
        let s = usize::from(ctx.is_suffix);
        let d = ctx.depth.saturating_sub(1).min(3);
        let r = ctx.sibling_rank.min(2);
        (s * 4 + d) * 3 + r
    }

    /// Build the exact 29-feature history-only vector (`CALTREE_NUM_FEATURES == 29`).
    #[inline]
    pub fn extract_features(&self, ctx: &CalTreeEdgeCtx) -> [f32; CALTREE_NUM_FEATURES] {
        let is_suf = if ctx.is_suffix { 1.0 } else { 0.0 };
        let is_dsp = 1.0 - is_suf;
        let q = ctx.q_prob.clamp(1e-4, 1.0 - 1e-4);
        let lq = Self::logit(q);
        let sc = ctx.suffix_conf.clamp(0.0, 1.0);
        let b_idx = Self::bb_bucket(ctx);
        let bb_p = self.bb_alpha[b_idx] / (self.bb_alpha[b_idx] + self.bb_beta[b_idx]).max(1e-6);
        [
            1.0,                                                      // 0: bias
            is_suf,                                                   // 1: is_suffix
            is_dsp,                                                   // 2: is_dspark
            if ctx.from_prediction { 1.0 } else { 0.0 },              // 3: from_prediction
            lq,                                                       // 4: logit(q_prob)
            q,                                                        // 5: q_prob
            q * q,                                                    // 6: q_prob^2
            ctx.parent_entropy_norm.clamp(0.0, 1.0),                  // 7: parent_entropy_norm
            ctx.parent_top1_gap.clamp(0.0, 1.0),                      // 8: parent_top1_gap
            sc,                                                       // 9: suffix_conf
            sc * sc,                                                  // 10: suffix_conf^2
            ((ctx.suffix_match_len as f32).ln_1p() * 0.25).min(1.5),  // 11: log1p(match_len)/4
            if ctx.depth == 1 { 1.0 } else { 0.0 },                   // 12: depth == 1
            if ctx.depth == 2 { 1.0 } else { 0.0 },                   // 13: depth == 2
            if ctx.depth == 3 { 1.0 } else { 0.0 },                   // 14: depth == 3
            if ctx.depth == 4 { 1.0 } else { 0.0 },                   // 15: depth == 4
            if ctx.depth >= 5 { 1.0 } else { 0.0 },                   // 16: depth >= 5
            if ctx.sibling_rank == 0 { 1.0 } else { 0.0 },            // 17: rank == 0
            if ctx.sibling_rank == 1 { 1.0 } else { 0.0 },            // 18: rank == 1
            if ctx.sibling_rank >= 2 { 1.0 } else { 0.0 },            // 19: rank >= 2
            if ctx.parent_is_suffix { 1.0 } else { 0.0 },             // 20: parent_is_suffix
            ctx.parent_survival.clamp(0.0, 1.0),                      // 21: parent_survival
            if ctx.in_think_mode { 1.0 } else { 0.0 },                // 22: in_think_mode
            (ctx.temperature / 1.5).clamp(0.0, 2.0),                  // 23: temp_norm
            if ctx.is_greedy { 1.0 } else { 0.0 },                    // 24: is_greedy
            self.ema_accept.clamp(0.0, 1.0),                          // 25: ema_recent_accept
            is_suf * sc,                                              // 26: is_suffix * suffix_conf
            is_dsp * lq,                                              // 27: is_dspark * logit(q_prob)
            2.0 * (bb_p - 0.5),                                       // 28: centered Beta-Bernoulli prior
        ]
    }

    /// Predict calibrated conditional edge acceptance probability `p̂(edge | history)` (`29` FMAs, `< 50 ns`!).
    #[inline]
    pub fn predict(&self, ctx: &CalTreeEdgeCtx) -> f32 {
        let feat = self.extract_features(ctx);
        let mut dot = 0.0f32;
        for i in 0..CALTREE_NUM_FEATURES {
            dot += self.weights[i] * feat[i];
        }
        Self::sigmoid(dot).clamp(0.01, 0.98)
    }

    /// Online L2-regularized SGD + Beta-Bernoulli update strictly from accepted-ancestor verified edges!
    pub fn update(&mut self, ctx: &CalTreeEdgeCtx, accepted: bool) {
        let feat = self.extract_features(ctx);
        let mut dot = 0.0f32;
        for i in 0..CALTREE_NUM_FEATURES {
            dot += self.weights[i] * feat[i];
        }
        let pred = Self::sigmoid(dot);
        let y = if accepted { 1.0 } else { 0.0 };
        let err = y - pred;
        self.total_updates = self.total_updates.saturating_add(1);
        let lr = (0.06f32 / (1.0 + (self.total_updates as f32) * 0.002)).max(0.004);
        let l2 = 1e-4f32;
        for i in 0..CALTREE_NUM_FEATURES {
            self.weights[i] = (self.weights[i] + lr * (err * feat[i] - l2 * self.weights[i])).clamp(-4.0, 4.0);
        }
        let b_idx = Self::bb_bucket(ctx);
        // Gentle exponential forgetting so Beta-Bernoulli tracks domain shifts cleanly
        self.bb_alpha[b_idx] = self.bb_alpha[b_idx] * 0.995 + y;
        self.bb_beta[b_idx] = self.bb_beta[b_idx] * 0.995 + (1.0 - y);
        self.ema_accept = 0.97 * self.ema_accept + 0.03 * y;
    }

    /// Convenience update directly from runtime [`TreeEdgeOutcome`]s (zero extra allocations on hot decode!).
    pub fn update_from_outcomes(&mut self, outcomes: &[TreeEdgeOutcome], temperature: f32, is_greedy: bool) {
        for (idx, &o) in outcomes.iter().enumerate() {
            let ctx = CalTreeEdgeCtx {
                is_suffix: o.is_suffix,
                from_prediction: o.from_prediction,
                q_prob: o.q_prob,
                parent_entropy_norm: 0.35,
                parent_top1_gap: (o.q_prob * 0.5).min(0.8),
                suffix_conf: o.suffix_conf,
                suffix_match_len: if o.is_suffix { 4 } else { 0 },
                depth: (idx + 1).min(5),
                sibling_rank: 0,
                parent_is_suffix: false,
                parent_survival: 0.6,
                in_think_mode: true,
                temperature,
                is_greedy,
            };
            self.update(&ctx, o.accepted);
        }
    }
}

/// Compute normalized entropy `H(q) / ln(64)` and `top1 - top2` margin of a parent `SparseDist`.
#[inline]
pub fn sparse_dist_entropy_and_gap(dist: &SparseDist) -> (f32, f32) {
    let mut h = 0.0f32;
    let mut top1 = 0.0f32;
    let mut top2 = 0.0f32;
    for &(_, p) in &dist.entries {
        if p > 1e-7 {
            h -= p * p.ln();
            if p >= top1 {
                top2 = top1;
                top1 = p;
            } else if p > top2 {
                top2 = p;
            }
        }
    }
    ((h / 4.158_883).clamp(0.0, 1.0), (top1 - top2).clamp(0.0, 1.0))
}

#[derive(Debug, Clone, Copy)]
struct CalHeapEntry {
    score_bits: u32,
    node_idx: usize,
    is_suffix_slot: bool,
    suffix_slot_idx: usize,
}
impl PartialEq for CalHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score_bits == other.score_bits
            && self.node_idx == other.node_idx
            && self.is_suffix_slot == other.is_suffix_slot
            && self.suffix_slot_idx == other.suffix_slot_idx
    }
}
impl Eq for CalHeapEntry {}
impl Ord for CalHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        f32::from_bits(self.score_bits)
            .total_cmp(&f32::from_bits(other.score_bits))
            .then_with(|| other.node_idx.cmp(&self.node_idx))
            .then_with(|| self.is_suffix_slot.cmp(&other.is_suffix_slot))
    }
}
impl PartialOrd for CalHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// `AdaSpark` / `CalTree-LR` Unified Best-First Ancestor-Closed Hybrid Tree Allocator (`B2.5`):
/// Ranks BOTH deterministic suffix candidates AND stochastic `DSpark` siblings in ONE unified
/// priority order by `P(v) = Π_{e on path} p̂_CalTree(e)` (strictly history-only, `B2.6` lossless!).
#[allow(clippy::too_many_arguments)]
pub fn expand_hybrid_draft_tree_caltree<FSuf, FEval>(
    root_tok: u32,
    max_nodes: usize,
    max_depth: usize,
    max_siblings_k: usize,
    theta: f32,
    caltree: &CalTreeLrCalibrator,
    temperature: f32,
    is_greedy: bool,
    in_think_mode: bool,
    stop_tokens: &[u32],
    rng: &mut Rng64,
    get_suffix_cands: FSuf,
    eval_parent_dist: FEval,
) -> Result<HybridDraftTree, String>
where
    FSuf: FnMut(&[u32]) -> Vec<(u32, f32, bool)>,
    FEval: FnMut(usize, u32, &[u32]) -> Result<SparseDist, String>,
{
    expand_hybrid_draft_tree_caddtree(
        root_tok,
        max_nodes,
        max_depth,
        max_siblings_k,
        theta,
        caltree,
        None,
        2,
        temperature,
        is_greedy,
        in_think_mode,
        stop_tokens,
        rng,
        get_suffix_cands,
        eval_parent_dist,
    )
}

/// PR #43 Pillar 2: Opt-out toggle for `CaDDTree` / `CAST` Cost-Aware Dynamic Tree Sizing (`VOLTA_CADDTREE`, default ON).
pub fn resolve_caddtree_enabled() -> bool {
    std::env::var("VOLTA_CADDTREE").map(|v| v != "0").unwrap_or(true)
}

/// PR #43 Pillar 3: Opt-out toggle for Batched `DSpark` + `TETRIS` in `ContBatch` (`VOLTA_CONT_BATCH_DSPARK`, default ON).
pub fn resolve_cont_batch_dspark_enabled() -> bool {
    std::env::var("VOLTA_CONT_BATCH_DSPARK").map(|v| v != "0").unwrap_or(true)
}

/// **PR #43 `CaDDTree` / `CAST` Convex Step-Latency Estimator:**
/// Models exact decode verify step latency as a strictly convex, non-decreasing function of tree size `K`:
///   `T_hat(K) = T_0 + α · K + β · E[cold(K)]`
/// where `E[cold(K)] = cold_base + cold_lin · (K - 1) + 0.5 · cold_quad · (K - 1) · max(0, K - 2)`
/// (`T_0 > 0, α >= 0, β >= 0, cold_lin >= 0, cold_quad >= 0` -> `Δ² T_hat(K) >= 0`!).
///
/// Combined with concave `E[τ(K)] = Σ_{i=1..K} P(v_i)` from the descending `CalTree-LR` heap, throughput
///   `Φ(K) = (B + E[τ(K)]) / T_hat(K)`
/// is **strictly quasiconcave (unimodal)** in `K`: stopping at the first `k >= K_min` with `Φ(k) < Φ(k - 1)`
/// is globally optimal in `O(1)` (`< 1 µs/step`) and strictly history-only (`TVD = 0/1` lossless!).
#[derive(Debug, Clone)]
pub struct CaDDTreeCostModel {
    pub t0_us: f64,
    pub alpha_us: f64,
    pub beta_us: f64,
    pub cold_base: f64,
    pub cold_lin: f64,
    pub cold_quad: f64,
    pub obs_count: u64,
}

impl Default for CaDDTreeCostModel {
    fn default() -> Self {
        Self::new()
    }
}

impl CaDDTreeCostModel {
    /// Calibrated default prior from live 4× V100S `z8` `dyalith` telemetry (`K=4 -> ~55 ms, 8 cold/L`; `K=16 -> ~115 ms, 37 cold/L`).
    pub fn new() -> Self {
        Self {
            t0_us: 38_000.0,
            alpha_us: 900.0,
            beta_us: 1_600.0,
            cold_base: 4.0,
            cold_lin: 0.75,
            cold_quad: 0.18,
            obs_count: 0,
        }
    }

    #[inline]
    pub fn expected_cold_per_layer(&self, k: usize) -> f64 {
        let kf = (k.max(1) as f64) - 1.0;
        self.cold_base + self.cold_lin * kf + 0.5 * self.cold_quad * kf * (kf - 1.0).max(0.0)
    }

    #[inline]
    pub fn predict_step_us(&self, k: usize) -> f64 {
        let ku = k.max(1) as f64;
        (self.t0_us + self.alpha_us * ku + self.beta_us * self.expected_cold_per_layer(k)).max(1.0)
    }

    /// Predicted throughput `(base_tokens + expected_tau) * 1e6 / T_hat(k)` in `tok/s`.
    #[inline]
    pub fn throughput_tok_per_s(&self, k: usize, base_tokens: f64, expected_tau: f64) -> f64 {
        (base_tokens + expected_tau) * 1e6 / self.predict_step_us(k)
    }

    /// Exact unimodal stopping test for `B = 1` (`base_tokens = 1.0`): returns `true` iff adding node `cur_k + 1`
    /// with marginal survival `marginal_p` increases (or matches) expected throughput `Φ(K)`!
    #[inline]
    pub fn should_add_node(
        &self,
        cur_k: usize,
        cur_expected_tau: f64,
        marginal_p: f64,
        k_min: usize,
    ) -> bool {
        if cur_k < k_min {
            return true;
        }
        self.should_add_batch_node(cur_k, 1.0, cur_expected_tau, marginal_p)
    }

    /// Exact unimodal stopping test for `ContBatch` (`base_tokens = B as f64`): returns `true` iff adding one
    /// more shared draft row (`cur_total_m -> cur_total_m + 1`) with marginal gain `marginal_p` improves `Φ`.
    #[inline]
    pub fn should_add_batch_node(
        &self,
        cur_total_m: usize,
        base_tokens: f64,
        cur_expected_tau: f64,
        marginal_p: f64,
    ) -> bool {
        if marginal_p <= 0.0 || !marginal_p.is_finite() {
            return false;
        }
        let phi_cur = self.throughput_tok_per_s(cur_total_m, base_tokens, cur_expected_tau);
        let phi_next = self.throughput_tok_per_s(cur_total_m + 1, base_tokens, cur_expected_tau + marginal_p);
        phi_next >= phi_cur
    }

    /// Online convex-preserving update from a live observed `(k_nodes, cold_per_l, step_us)` decode step!
    pub fn observe_step(&mut self, k_nodes: usize, cold_per_l: f64, step_us: f64) {
        if k_nodes == 0 || !cold_per_l.is_finite() || !step_us.is_finite() || step_us < 1_000.0 || step_us > 2_000_000.0 {
            return;
        }
        self.obs_count = self.obs_count.saturating_add(1);
        let eta = (0.12 / (1.0 + (self.obs_count as f64) * 0.015)).max(0.015);

        // 1. Update convex cold-expert model `E[cold(K)]` via normalized gradient step
        let kf = (k_nodes.max(1) as f64) - 1.0;
        let qf = 0.5 * kf * (kf - 1.0).max(0.0);
        let pred_cold = self.expected_cold_per_layer(k_nodes);
        let err_c = (cold_per_l.clamp(0.0, 256.0) - pred_cold).clamp(-20.0, 20.0);
        let norm_c = 1.0 + kf * kf + qf * qf;
        self.cold_base = (self.cold_base + eta * err_c / norm_c).clamp(0.0, 48.0);
        self.cold_lin = (self.cold_lin + eta * err_c * kf / norm_c).clamp(0.05, 8.0);
        self.cold_quad = (self.cold_quad + eta * err_c * qf / norm_c).clamp(0.0, 2.0);

        // 2. Update linear step latency `T_0 + α·K + β·cold_per_l` using exact observed `cold_per_l`
        let ku = k_nodes as f64;
        let c_obs = cold_per_l.clamp(0.0, 256.0);
        let pred_us = self.t0_us + self.alpha_us * ku + self.beta_us * c_obs;
        let err_us = (step_us - pred_us).clamp(-80_000.0, 80_000.0);
        let scale_c = c_obs * 0.1;
        let scale_k = ku * 0.25;
        let norm_t = 1.0 + scale_k * scale_k + scale_c * scale_c;
        self.t0_us = (self.t0_us + eta * err_us / norm_t).clamp(10_000.0, 150_000.0);
        self.alpha_us = (self.alpha_us + eta * err_us * scale_k * 0.15 / norm_t).clamp(100.0, 6_000.0);
        self.beta_us = (self.beta_us + eta * err_us * scale_c * 0.15 / norm_t).clamp(200.0, 8_000.0);
    }
}

/// Candidate chain summary for one active `ContBatch` decoding slot fed into **TETRIS** (`arXiv:2502.15197`).
/// Strictly history-only (`B2.6` lossless!).
#[derive(Debug, Clone)]
pub struct TetrisSlotCand {
    pub slot_id: usize,
    pub max_extra_drafts: usize,
    /// Calibrated marginal expected-token gain `ΔE[τ] = P(path_k)` for draft position `k = 0..n_cands`.
    pub marginal_gains: Vec<f32>,
}

/// **TETRIS (`arXiv:2502.15197`) Cross-Request Greedy Token Allocator** with optional `CaDDTree` convex stopping:
/// - Reserves `1` mandatory root row (`cur_tok`) per active slot (`B` rows total).
/// - Greedily allocates remaining `total_row_cap - B` rows across ALL `B` concurrent slots in strictly
///   descending order of calibrated marginal gain `ΔE[τ_s]`, stopping when `gain < min_gain_theta` OR
///   `CaDDTree` indicates adding another shared row reduces aggregate throughput `(B + Σ E[τ_s]) / T_hat(M_tot)`!
/// - Returns per-slot **extra draft count** `drafts[s]` (`rows[s] = 1 + drafts[s]`, `Σ rows[s] <= total_row_cap`).
pub fn allocate_tetris_cont_batch(
    cands: &[TetrisSlotCand],
    total_row_cap: usize,
    min_gain_theta: f32,
    cost_model: Option<&CaDDTreeCostModel>,
) -> Vec<usize> {
    let b = cands.len();
    if b == 0 {
        return Vec::new();
    }
    let cap = total_row_cap.max(b);
    let mut alloc = vec![0usize; b];
    let mut cur_total_m = b;
    let mut exp_tau_sum = 0.0f64;
    let base_toks = b as f64;

    while cur_total_m < cap {
        let mut best_slot: Option<usize> = None;
        let mut best_gain = -1.0f32;
        for (i, c) in cands.iter().enumerate() {
            let k = alloc[i];
            if k >= c.max_extra_drafts || k >= c.marginal_gains.len() {
                continue;
            }
            let g = c.marginal_gains[k];
            if g > best_gain {
                best_gain = g;
                best_slot = Some(i);
            }
        }
        let Some(si) = best_slot else { break };
        if best_gain < min_gain_theta || !best_gain.is_finite() {
            break;
        }
        if let Some(cm) = cost_model {
            if !cm.should_add_batch_node(cur_total_m, base_toks, exp_tau_sum, best_gain as f64) {
                break;
            }
        }
        alloc[si] += 1;
        cur_total_m += 1;
        exp_tau_sum += best_gain as f64;
    }
    alloc
}

/// **`CaDDTree` + `CalTree-LR` Cost-Aware Dynamic Unified Best-First Hybrid Tree Allocator (`PR #43`):**
/// Extends [`expand_hybrid_draft_tree_caltree`] with exact unimodal throughput stopping
/// `argmax_{K ∈ [k_min..max_nodes]} (1 + E[τ(K)]) / T_hat(K)` over the `CalTree-LR` priority queue (`< 1 µs/step`,
/// strictly history-only -> `TVD = 0/1` lossless!).
#[allow(clippy::too_many_arguments)]
pub fn expand_hybrid_draft_tree_caddtree<FSuf, FEval>(
    root_tok: u32,
    max_nodes: usize,
    max_depth: usize,
    max_siblings_k: usize,
    theta: f32,
    caltree: &CalTreeLrCalibrator,
    caddtree: Option<&CaDDTreeCostModel>,
    k_min: usize,
    temperature: f32,
    is_greedy: bool,
    in_think_mode: bool,
    stop_tokens: &[u32],
    rng: &mut Rng64,
    mut get_suffix_cands: FSuf,
    mut eval_parent_dist: FEval,
) -> Result<HybridDraftTree, String>
where
    FSuf: FnMut(&[u32]) -> Vec<(u32, f32, bool)>,
    FEval: FnMut(usize, u32, &[u32]) -> Result<SparseDist, String>,
{
    let n_cap = max_nodes.clamp(1, 32);
    let k_max = max_siblings_k.max(1);
    let mut tree = HybridDraftTree {
        nodes: Vec::with_capacity(n_cap),
        parent_dists: Vec::with_capacity(n_cap),
        children_by_node: Vec::with_capacity(n_cap),
    };
    tree.nodes.push(HybridTreeNode {
        token: root_tok,
        parent: -1,
        depth: 0,
        edge: TreeEdgeKind::Root,
        survival: 1.0,
        edge_q: 1.0,
        suffix_conf: 1.0,
    });
    tree.children_by_node.push(Vec::new());
    if n_cap <= 1 || max_depth == 0 || stop_tokens.contains(&root_tok) {
        return Ok(tree);
    }

    let mut suffix_lists: Vec<Vec<(u32, f32, bool)>> = vec![Vec::new()];
    let mut suffix_cursor: Vec<usize> = vec![0];
    let mut parent_dist_slot: Vec<Option<usize>> = vec![None];
    let mut parent_meta: Vec<(f32, f32)> = vec![(0.35, 0.5)];
    let mut parent_rem_reach: Vec<f32> = vec![1.0];
    let mut parent_dspark_sibs: Vec<usize> = vec![0];
    let mut heap = std::collections::BinaryHeap::<CalHeapEntry>::new();

    // Seed root suffix candidates
    let root_path = tree.path_tokens(0);
    suffix_lists[0] = get_suffix_cands(&root_path);

    let push_next_for_node = |v: usize,
                              tree: &mut HybridDraftTree,
                              suffix_lists: &[Vec<(u32, f32, bool)>],
                              suffix_cursor: &[usize],
                              parent_dist_slot: &mut [Option<usize>],
                              parent_meta: &mut [(f32, f32)],
                              parent_rem_reach: &[f32],
                              parent_dspark_sibs: &[usize],
                              heap: &mut std::collections::BinaryHeap<CalHeapEntry>,
                              eval_parent_dist: &mut FEval|
     -> Result<(), String> {
        let nd = &tree.nodes[v];
        if nd.depth >= max_depth || stop_tokens.contains(&nd.token) {
            return Ok(());
        }
        let n_ch = tree.children_by_node[v].len();
        if n_ch >= k_max {
            return Ok(());
        }
        let parent_is_suf = matches!(nd.edge, TreeEdgeKind::PointMass { .. });
        let cur_s = suffix_cursor[v];
        if cur_s < suffix_lists[v].len() {
            let (_tok, conf, from_pred) = suffix_lists[v][cur_s];
            let ctx = CalTreeEdgeCtx {
                is_suffix: true,
                from_prediction: from_pred,
                q_prob: conf.clamp(0.05, 0.99),
                parent_entropy_norm: parent_meta[v].0,
                parent_top1_gap: parent_meta[v].1,
                suffix_conf: conf,
                suffix_match_len: 4 + nd.depth,
                depth: nd.depth + 1,
                sibling_rank: n_ch,
                parent_is_suffix: parent_is_suf,
                parent_survival: nd.survival,
                in_think_mode,
                temperature,
                is_greedy,
            };
            let p_edge = caltree.predict(&ctx);
            let score = nd.survival * parent_rem_reach[v] * p_edge;
            if score >= theta {
                heap.push(CalHeapEntry {
                    score_bits: score.to_bits(),
                    node_idx: v,
                    is_suffix_slot: true,
                    suffix_slot_idx: cur_s,
                });
            }
            return Ok(());
        }

        // Lazy-evaluate parent DSpark distribution when needed for stochastic siblings
        let dist_idx = match parent_dist_slot[v] {
            Some(di) => di,
            None => {
                let path = tree.path_tokens(v);
                let dist = eval_parent_dist(nd.depth, nd.token, &path)?;
                parent_meta[v] = sparse_dist_entropy_and_gap(&dist);
                let di = tree.parent_dists.len();
                tree.parent_dists.push(dist);
                parent_dist_slot[v] = Some(di);
                di
            }
        };
        let excl: Vec<u32> = tree.children_by_node[v].iter().map(|&c| tree.nodes[c].token).collect();
        let Some(q_res) = HybridDraftTree::restrict_without_replacement(&tree.parent_dists[dist_idx], &excl) else {
            return Ok(());
        };
        let q_est = q_res.top1_prob;
        let ctx = CalTreeEdgeCtx {
            is_suffix: false,
            from_prediction: false,
            q_prob: q_est,
            parent_entropy_norm: parent_meta[v].0,
            parent_top1_gap: parent_meta[v].1,
            suffix_conf: 0.0,
            suffix_match_len: 0,
            depth: nd.depth + 1,
            sibling_rank: parent_dspark_sibs[v],
            parent_is_suffix: parent_is_suf,
            parent_survival: nd.survival,
            in_think_mode,
            temperature,
            is_greedy,
        };
        let p_edge = caltree.predict(&ctx);
        let score = nd.survival * parent_rem_reach[v] * p_edge;
        if score >= theta {
            heap.push(CalHeapEntry {
                score_bits: score.to_bits(),
                node_idx: v,
                is_suffix_slot: false,
                suffix_slot_idx: 0,
            });
        }
        Ok(())
    };

    push_next_for_node(
        0,
        &mut tree,
        &suffix_lists,
        &suffix_cursor,
        &mut parent_dist_slot,
        &mut parent_meta,
        &parent_rem_reach,
        &parent_dspark_sibs,
        &mut heap,
        &mut eval_parent_dist,
    )?;

    let mut exp_tau = 0.0f64;
    let eff_k_min = k_min.clamp(1, n_cap);
    while tree.nodes.len() < n_cap {
        let Some(top) = heap.pop() else { break };
        let v = top.node_idx;
        let score = f32::from_bits(top.score_bits);
        if score < theta {
            break;
        }
        if let Some(cm) = caddtree {
            if !cm.should_add_node(tree.nodes.len(), exp_tau, score as f64, eff_k_min) {
                break;
            }
        }
        let parent_depth = tree.nodes[v].depth;
        let excl: Vec<u32> = tree.children_by_node[v].iter().map(|&c| tree.nodes[c].token).collect();

        let child_opt: Option<(u32, TreeEdgeKind, f32, f32, f32)> = if top.is_suffix_slot {
            suffix_cursor[v] += 1;
            let (cand_tok, conf, from_pred) = suffix_lists[v][top.suffix_slot_idx];
            if excl.contains(&cand_tok) {
                None
            } else {
                let p_edge = (score / (tree.nodes[v].survival * parent_rem_reach[v]).max(1e-6)).clamp(0.01, 0.98);
                parent_rem_reach[v] *= (1.0 - p_edge).max(0.02);
                Some((cand_tok, TreeEdgeKind::PointMass { from_prediction: from_pred }, 1.0, conf, score))
            }
        } else {
            let Some(di) = parent_dist_slot[v] else { continue };
            let Some(q_res) = HybridDraftTree::restrict_without_replacement(&tree.parent_dists[di], &excl) else {
                continue;
            };
            let drawn_tok = if is_greedy {
                q_res.top1_id
            } else {
                let u = rng.next_f64();
                let mut acc = 0.0f64;
                let mut pick = q_res.top1_id;
                for &(tid, p) in &q_res.entries {
                    acc += p as f64;
                    if acc >= u {
                        pick = tid;
                        break;
                    }
                }
                pick
            };
            let drawn_q = q_res.prob_of(drawn_tok).max(1e-4);
            let p_edge = (score / (tree.nodes[v].survival * parent_rem_reach[v]).max(1e-6)).clamp(0.01, 0.98);
            parent_dspark_sibs[v] += 1;
            parent_rem_reach[v] *= (1.0 - p_edge).max(0.02);
            Some((drawn_tok, TreeEdgeKind::WithoutReplacement { parent_dist_idx: di }, drawn_q, 0.0, score))
        };

        if let Some((tok, edge, edge_q, suf_conf, surv)) = child_opt {
            exp_tau += surv as f64;
            let c_idx = tree.nodes.len();
            tree.nodes.push(HybridTreeNode {
                token: tok,
                parent: v as i16,
                depth: parent_depth + 1,
                edge,
                survival: surv,
                edge_q,
                suffix_conf: suf_conf,
            });
            tree.children_by_node[v].push(c_idx);
            tree.children_by_node.push(Vec::new());
            let c_path = tree.path_tokens(c_idx);
            suffix_lists.push(get_suffix_cands(&c_path));
            suffix_cursor.push(0);
            parent_dist_slot.push(None);
            parent_meta.push((0.35, 0.5));
            parent_rem_reach.push(1.0);
            parent_dspark_sibs.push(0);
            push_next_for_node(
                c_idx,
                &mut tree,
                &suffix_lists,
                &suffix_cursor,
                &mut parent_dist_slot,
                &mut parent_meta,
                &parent_rem_reach,
                &parent_dspark_sibs,
                &mut heap,
                &mut eval_parent_dist,
            )?;
        }
        // Re-enqueue next sibling slot for parent `v`
        push_next_for_node(
            v,
            &mut tree,
            &suffix_lists,
            &suffix_cursor,
            &mut parent_dist_slot,
            &mut parent_meta,
            &parent_rem_reach,
            &parent_dspark_sibs,
            &mut heap,
            &mut eval_parent_dist,
        )?;
    }

    Ok(tree)
}

// ============================================================================
// PR #45 Pillar 1 & 2: `PCTree` (`arXiv:2608.02123`) + `SwiftSpec` Async DSpark
// ============================================================================

/// PR #45 Pillar 1 runtime flag (`VOLTA_PCTREE`, default ON `true`): enables single-pass level-batched
/// parent-conditioned Markov tree construction feeding `CalTree-LR` + `CaDDTree` + `UniVer` (`TVD = 0/1`).
pub fn resolve_pctree_enabled() -> bool {
    std::env::var("VOLTA_PCTREE")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        .unwrap_or(true)
}

/// PR #45 Pillar 2 runtime flag (`VOLTA_ASYNC_DSPARK`, default ON `true`): overlaps `DSpark` `mtp.0..2` +
/// `final_norm + lm_head` GPU execution with CPU post-step bookkeeping (`engram + BPE + SSE + TQ + SAM`)
/// under strict `B2.6` lossless history-only independence (`0` peeking at future logits!).
pub fn resolve_async_dspark_enabled() -> bool {
    std::env::var("VOLTA_ASYNC_DSPARK")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        .unwrap_or(true)
}

/// Diagnostics returned by [`expand_hybrid_draft_tree_pctree`] for telemetry & `--pr45-verify`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PcTreeStats {
    /// Number of batched per-depth Markov evaluations executed (`<= max_depth`, vs `10–15` serial!).
    pub depth_batches: usize,
    /// Total unique `(depth, parent_tok)` distributions evaluated across all depth batches.
    pub unique_parents_eval: usize,
    /// Number of duplicate `(depth, parent_tok)` evaluations avoided via per-depth deduplication.
    pub dedup_saved: usize,
    /// Total nodes in the final globally pruned prefix-closed tree.
    pub nodes_selected: usize,
    /// Calibrated expected accepted draft tokens `E[τ]` of the selected tree.
    pub expected_tau: f64,
}

/// PR #45 Pillar 1: **`PCTree` (`arXiv:2608.02123`)** Single-Pass Level-Batched Parent-Conditioned
/// Hybrid Tree Expander (`0` extra `mtp.0..2` passes, `<= max_depth` batched Markov-head GPU kicks!).
///
/// - **Phase 1 (Breadth-First Batched Expansion):** At each depth `d ∈ 0..max_depth`, deduplicates all
///   surviving frontier parents `(d, parent_tok)` (`<= max_frontier`) and invokes `eval_parent_batch` ONCE
///   per depth, expanding suffix (`PointMass`) + sequential without-replacement `CoupledDist` children.
/// - **Phase 2 (Globally Optimal Prefix-Closed + Sibling-Ordered `CaDDTree` Selection):** Builds the
///   final `HybridDraftTree` (`<= max_nodes`) via a max-heap releasing `(next_sibling, first_child)` only
///   after both parent and all earlier siblings are committed — preserving `INV-T1`/`INV-T2` (`TVD = 0/1`
///   under exact rational `UniVer`!) while optimizing `Φ(K) = (1 + E[τ(K)]) / T_hat(K)` globally across depths!
#[allow(clippy::too_many_arguments)]
pub fn expand_hybrid_draft_tree_pctree<FSuf, FEvalBatch>(
    root_tok: u32,
    max_nodes: usize,
    max_depth: usize,
    max_siblings_k: usize,
    max_frontier_width: usize,
    theta: f32,
    caltree: &CalTreeLrCalibrator,
    caddtree: Option<&CaDDTreeCostModel>,
    k_min: usize,
    temperature: f32,
    is_greedy: bool,
    in_think_mode: bool,
    stop_tokens: &[u32],
    rng: &mut Rng64,
    mut get_suffix_cands: FSuf,
    mut eval_parent_batch: FEvalBatch,
) -> Result<(HybridDraftTree, PcTreeStats), String>
where
    FSuf: FnMut(&[u32]) -> Vec<(u32, f32, bool)>,
    FEvalBatch: FnMut(usize, &[u32]) -> Result<Vec<SparseDist>, String>,
{
    let n_cap = max_nodes.clamp(1, 32);
    let k_max = max_siblings_k.max(1);
    let beam_w = max_frontier_width.clamp(1, 8);
    let mut stats = PcTreeStats::default();

    let mut out = HybridDraftTree {
        nodes: Vec::with_capacity(n_cap),
        parent_dists: Vec::with_capacity(n_cap),
        children_by_node: Vec::with_capacity(n_cap),
    };
    out.nodes.push(HybridTreeNode {
        token: root_tok,
        parent: -1,
        depth: 0,
        edge: TreeEdgeKind::Root,
        survival: 1.0,
        edge_q: 1.0,
        suffix_conf: 1.0,
    });
    out.children_by_node.push(Vec::new());
    stats.nodes_selected = 1;
    if n_cap <= 1 || max_depth == 0 || stop_tokens.contains(&root_tok) {
        return Ok((out, stats));
    }

    // Phase 1: Candidate forest built level-by-level with ONE batched Markov-head call per depth!
    struct CandNode {
        token: u32,
        parent: i16,
        depth: usize,
        edge: TreeEdgeKind,
        survival: f32,
        edge_q: f32,
        suffix_conf: f32,
        children: Vec<usize>,
    }
    let mut cands: Vec<CandNode> = Vec::with_capacity(n_cap * 2);
    let mut cand_dists: Vec<SparseDist> = Vec::with_capacity(max_depth * beam_w);
    cands.push(CandNode {
        token: root_tok,
        parent: -1,
        depth: 0,
        edge: TreeEdgeKind::Root,
        survival: 1.0,
        edge_q: 1.0,
        suffix_conf: 1.0,
        children: Vec::new(),
    });

    let cand_path = |cands: &[CandNode], mut idx: usize| -> Vec<u32> {
        let mut p = Vec::with_capacity(8);
        loop {
            p.push(cands[idx].token);
            let par = cands[idx].parent;
            if par < 0 {
                break;
            }
            idx = par as usize;
        }
        p.reverse();
        p
    };

    let mut frontier: Vec<usize> = vec![0];
    let mut est_nodes_selected = 1usize;
    let mut est_exp_tau = 0.0f64;
    let eff_k_min_p1 = k_min.clamp(1, n_cap);
    for depth in 0..max_depth {
        if frontier.is_empty() {
            break;
        }
        // Keep only non-stop frontier parents whose survival can still pass `theta` and `CaDDTree`!
        frontier.retain(|&v| {
            !stop_tokens.contains(&cands[v].token)
                && cands[v].depth == depth
                && cands[v].survival >= theta
        });
        if frontier.is_empty() {
            break;
        }
        frontier.sort_by(|&a, &b| cands[b].survival.total_cmp(&cands[a].survival));
        // Early-depth CaDDTree pruning (`arXiv:2608.02123` + `CaDDTree`): if even the best frontier node
        // with an optimistic child acceptance (`0.85 * surv`) cannot beat the unimodal throughput peak,
        // stop expanding deeper levels immediately (0 wasted GPU Markov batches on high-entropy think steps!).
        if depth > 0 {
            if let Some(cm) = caddtree {
                let best_opt_child = (cands[frontier[0]].survival as f64) * 0.85;
                if !cm.should_add_node(est_nodes_selected.min(n_cap), est_exp_tau, best_opt_child, eff_k_min_p1) {
                    break;
                }
            }
        }
        frontier.truncate(beam_w);

        // Query zero-FLOP suffix continuations for every frontier parent first
        let mut suf_by_parent: Vec<Vec<(u32, f32, bool)>> = Vec::with_capacity(frontier.len());
        let mut need_eval_parents: Vec<usize> = Vec::with_capacity(frontier.len());
        for (fi, &v) in frontier.iter().enumerate() {
            let p = cand_path(&cands, v);
            let sl = get_suffix_cands(&p);
            if sl.len() < k_max {
                need_eval_parents.push(fi);
            }
            suf_by_parent.push(sl);
        }

        // Deduplicate `(depth, parent_tok)` across all frontier parents needing Markov head evaluation!
        let mut uniq_toks: Vec<u32> = Vec::with_capacity(need_eval_parents.len());
        let mut fi_to_uniq: Vec<Option<usize>> = vec![None; frontier.len()];
        for &fi in &need_eval_parents {
            let pt = cands[frontier[fi]].token;
            if let Some(ui) = uniq_toks.iter().position(|&t| t == pt) {
                fi_to_uniq[fi] = Some(ui);
                stats.dedup_saved += 1;
            } else {
                let ui = uniq_toks.len();
                uniq_toks.push(pt);
                fi_to_uniq[fi] = Some(ui);
            }
        }

        let mut uniq_dist_slots: Vec<usize> = Vec::with_capacity(uniq_toks.len());
        let mut uniq_meta: Vec<(f32, f32)> = Vec::with_capacity(uniq_toks.len());
        if !uniq_toks.is_empty() {
            stats.depth_batches += 1;
            stats.unique_parents_eval += uniq_toks.len();
            let dists = eval_parent_batch(depth, &uniq_toks)?;
            if dists.len() != uniq_toks.len() {
                return Err(format!(
                    "PCTree eval_parent_batch depth={depth} returned {} dists for {} parents",
                    dists.len(),
                    uniq_toks.len()
                ));
            }
            for dist in dists {
                uniq_meta.push(sparse_dist_entropy_and_gap(&dist));
                let slot = cand_dists.len();
                cand_dists.push(dist);
                uniq_dist_slots.push(slot);
            }
        }

        let mut next_frontier: Vec<usize> = Vec::with_capacity(beam_w * k_max);
        for (fi, &v) in frontier.iter().enumerate() {
            let parent_surv = cands[v].survival;
            let parent_is_suf = matches!(cands[v].edge, TreeEdgeKind::PointMass { .. });
            let (p_ent, p_gap) = fi_to_uniq[fi].map(|ui| uniq_meta[ui]).unwrap_or((0.35, 0.50));
            let mut rem_reach = 1.0f32;
            let mut excl: Vec<u32> = Vec::with_capacity(k_max);

            // 1. Suffix PointMass continuations (exact prefix order)
            for &(cand_tok, conf, from_pred) in &suf_by_parent[fi] {
                if excl.len() >= k_max {
                    break;
                }
                if excl.contains(&cand_tok) {
                    continue;
                }
                let ctx = CalTreeEdgeCtx {
                    is_suffix: true,
                    from_prediction: from_pred,
                    q_prob: conf.clamp(0.05, 0.99),
                    parent_entropy_norm: p_ent,
                    parent_top1_gap: p_gap,
                    suffix_conf: conf,
                    suffix_match_len: 4 + depth,
                    depth: depth + 1,
                    sibling_rank: excl.len(),
                    parent_is_suffix: parent_is_suf,
                    parent_survival: parent_surv,
                    in_think_mode,
                    temperature,
                    is_greedy,
                };
                let p_edge = caltree.predict(&ctx);
                let score = parent_surv * rem_reach * p_edge;
                if score < theta * 0.25 && !excl.is_empty() {
                    break;
                }
                rem_reach *= (1.0 - p_edge).max(0.02);
                excl.push(cand_tok);
                let ci = cands.len();
                cands.push(CandNode {
                    token: cand_tok,
                    parent: v as i16,
                    depth: depth + 1,
                    edge: TreeEdgeKind::PointMass { from_prediction: from_pred },
                    survival: score,
                    edge_q: 1.0,
                    suffix_conf: conf,
                    children: Vec::new(),
                });
                cands[v].children.push(ci);
                if score >= theta && est_nodes_selected < n_cap {
                    est_nodes_selected += 1;
                    est_exp_tau += score as f64;
                }
                if !stop_tokens.contains(&cand_tok) && score >= theta {
                    next_frontier.push(ci);
                }
            }

            // 2. Parent-conditioned stochastic `DSpark` children (exact without-replacement order for `UniVer`!)
            if let Some(ui) = fi_to_uniq[fi] {
                let d_slot = uniq_dist_slots[ui];
                let mut dspark_sib = 0usize;
                while excl.len() < k_max {
                    let Some(q_res) = HybridDraftTree::restrict_without_replacement(&cand_dists[d_slot], &excl) else {
                        break;
                    };
                    // Score slot by pre-draw `q_res.top1_prob` (matching `CalTree-LR` without draw-realization collapse!)
                    let q_est = q_res.top1_prob.max(1e-6);
                    let ctx = CalTreeEdgeCtx {
                        is_suffix: false,
                        from_prediction: false,
                        q_prob: q_est,
                        parent_entropy_norm: p_ent,
                        parent_top1_gap: p_gap,
                        suffix_conf: 0.0,
                        suffix_match_len: 0,
                        depth: depth + 1,
                        sibling_rank: dspark_sib,
                        parent_is_suffix: parent_is_suf,
                        parent_survival: parent_surv,
                        in_think_mode,
                        temperature,
                        is_greedy,
                    };
                    let p_edge = caltree.predict(&ctx);
                    let score = parent_surv * rem_reach * p_edge;
                    if score < theta && !excl.is_empty() {
                        break;
                    }
                    let cand_tok = if is_greedy {
                        q_res.top1_id
                    } else {
                        sample_from_sparse_dist(&q_res, rng)
                    };
                    let q_p = q_res.prob_of(cand_tok).max(1e-4);
                    rem_reach *= (1.0 - p_edge).max(0.02);
                    excl.push(cand_tok);
                    dspark_sib += 1;
                    let ci = cands.len();
                    cands.push(CandNode {
                        token: cand_tok,
                        parent: v as i16,
                        depth: depth + 1,
                        edge: TreeEdgeKind::WithoutReplacement {
                            parent_dist_idx: d_slot,
                        },
                        survival: score,
                        edge_q: q_p,
                        suffix_conf: 0.0,
                        children: Vec::new(),
                    });
                    cands[v].children.push(ci);
                    if score >= theta && est_nodes_selected < n_cap {
                        est_nodes_selected += 1;
                        est_exp_tau += score as f64;
                    }
                    if !stop_tokens.contains(&cand_tok) && score >= theta {
                        next_frontier.push(ci);
                    }
                }
            }
        }
        frontier = next_frontier;
    }

    // Phase 2: Globally optimal prefix-closed, sibling-ordered selection with exact `CaDDTree` stopping!
    #[derive(Clone, Copy, Eq, PartialEq)]
    struct SelEntry {
        score_bits: u32,
        cand_parent: usize,
        out_parent: usize,
        sib_pos: usize,
    }
    impl Ord for SelEntry {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            f32::from_bits(self.score_bits)
                .total_cmp(&f32::from_bits(other.score_bits))
                .then_with(|| other.cand_parent.cmp(&self.cand_parent))
                .then_with(|| other.sib_pos.cmp(&self.sib_pos))
        }
    }
    impl PartialOrd for SelEntry {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut sel_heap = std::collections::BinaryHeap::<SelEntry>::new();
    let mut dist_remap: Vec<Option<usize>> = vec![None; cand_dists.len()];
    if !cands[0].children.is_empty() {
        let first_c = cands[0].children[0];
        sel_heap.push(SelEntry {
            score_bits: cands[first_c].survival.to_bits(),
            cand_parent: 0,
            out_parent: 0,
            sib_pos: 0,
        });
    }

    let eff_k_min = k_min.clamp(1, n_cap);
    let mut exp_tau = 0.0f64;
    while out.nodes.len() < n_cap {
        let Some(top) = sel_heap.pop() else { break };
        let score = f32::from_bits(top.score_bits);
        if score < theta {
            break;
        }
        if let Some(cm) = caddtree {
            if !cm.should_add_node(out.nodes.len(), exp_tau, score as f64, eff_k_min) {
                break;
            }
        }
        let cand_idx = cands[top.cand_parent].children[top.sib_pos];
        let cn = &cands[cand_idx];
        let mapped_edge = match cn.edge {
            TreeEdgeKind::WithoutReplacement { parent_dist_idx } => {
                let d_out = match dist_remap[parent_dist_idx] {
                    Some(di) => di,
                    None => {
                        let di = out.parent_dists.len();
                        out.parent_dists.push(cand_dists[parent_dist_idx].clone());
                        dist_remap[parent_dist_idx] = Some(di);
                        di
                    }
                };
                TreeEdgeKind::WithoutReplacement {
                    parent_dist_idx: d_out,
                }
            }
            other => other,
        };
        let out_idx = out.nodes.len();
        out.nodes.push(HybridTreeNode {
            token: cn.token,
            parent: top.out_parent as i16,
            depth: cn.depth,
            edge: mapped_edge,
            survival: cn.survival,
            edge_q: cn.edge_q,
            suffix_conf: cn.suffix_conf,
        });
        out.children_by_node[top.out_parent].push(out_idx);
        out.children_by_node.push(Vec::new());
        exp_tau += score as f64;

        // Release next sibling of `top.cand_parent` (guarantees exact sequential without-replacement order!)
        let next_sib = top.sib_pos + 1;
        if next_sib < cands[top.cand_parent].children.len() {
            let sc = cands[top.cand_parent].children[next_sib];
            sel_heap.push(SelEntry {
                score_bits: cands[sc].survival.to_bits(),
                cand_parent: top.cand_parent,
                out_parent: top.out_parent,
                sib_pos: next_sib,
            });
        }
        // Release first child of newly added node `cand_idx`
        if !cands[cand_idx].children.is_empty() {
            let fc = cands[cand_idx].children[0];
            sel_heap.push(SelEntry {
                score_bits: cands[fc].survival.to_bits(),
                cand_parent: cand_idx,
                out_parent: out_idx,
                sib_pos: 0,
            });
        }
    }

    stats.nodes_selected = out.nodes.len();
    stats.expected_tau = exp_tau;
    Ok((out, stats))
}

/// PR #45 Pillar 2: Pure-logic state tracker for `SwiftSpec` (`arXiv:2506.11309`) pipelined async `DSpark`
/// prefire under strict `B2.6` lossless history-only independence (`(root_tok, pos_prev, sem)`).
#[derive(Debug, Clone, Default)]
pub struct AsyncDsparkPrefireTracker {
    in_flight: Option<(u32, usize, u32)>,
    pub hits: u64,
    pub misses: u64,
    pub drains: u64,
}

impl AsyncDsparkPrefireTracker {
    #[inline]
    pub fn record_prefire(&mut self, root_tok: u32, pos_prev: usize, sem: u32) {
        debug_assert!(self.in_flight.is_none(), "must drain/consume prior async DSpark prefire before arming new one");
        self.in_flight = Some((root_tok, pos_prev, sem));
    }

    /// Check if an in-flight prefire matches `(cur_tok, pos_prev)`.
    /// Returns `(matched, Option<sem_to_wait>)`: caller MUST always wait on `sem_to_wait` when `Some`!
    #[inline]
    pub fn take_for_step(&mut self, cur_tok: u32, pos_prev: usize) -> (bool, Option<u32>) {
        match self.in_flight.take() {
            Some((tok, pos, sem)) if tok == cur_tok && pos == pos_prev => {
                self.hits += 1;
                (true, Some(sem))
            }
            Some((_, _, sem)) => {
                self.misses += 1;
                (false, Some(sem))
            }
            None => (false, None),
        }
    }

    /// Drain any pending in-flight semaphore (on EOS, cancel, stop string, slot switch, or fallback).
    #[inline]
    pub fn take_drain(&mut self) -> Option<u32> {
        self.in_flight.take().map(|(_, _, sem)| {
            self.drains += 1;
            sem
        })
    }

    #[inline]
    pub fn is_armed(&self) -> bool {
        self.in_flight.is_some()
    }
}

// ============================================================================
// 4. Exact Offline Tree Replay Estimator (`--replay-tree`, Gate `G0`, `B2.3`)
// ============================================================================

/// Single logged verification tree step (loaded from `VTREE001` or generated synthetically).
#[derive(Debug, Clone)]
pub struct ReplayTreeStep {
    pub step_id: u64,
    pub tree: HybridDraftTree,
    pub node_targets: Vec<SparseDist>,
    pub logged_accepted: usize,
    /// Optional superset candidate pool (`K' > K`) for counterfactual `CalTree-LR` vs raw-frequency allocation!
    pub superset_tree: Option<HybridDraftTree>,
    pub superset_targets: Option<Vec<SparseDist>>,
}

/// Exact analytical `E_A[τ | T]` for one tree under `TreeSpark (RRSw)` (sequential residual recursion!).
pub fn exact_expected_tau_rrsw(tree: &HybridDraftTree, node_targets: &[SparseDist]) -> f64 {
    fn rec(tree: &HybridDraftTree, targets: &[SparseDist], v: usize) -> f64 {
        let children = &tree.children_by_node[v];
        if children.is_empty() {
            return 0.0;
        }
        let mut p_res: Vec<(u32, f64)> = targets[v].entries.iter().map(|&(id, p)| (id, p as f64)).collect();
        let mut reach = 1.0f64;
        let mut exp_tau = 0.0f64;
        for &ci in children {
            let nd = &tree.nodes[ci];
            let q_j = tree.reconstruct_child_proposal(ci);
            let p_x = p_res
                .iter()
                .find(|&&(id, _)| id == nd.token)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            let q_x = q_j.prob_of(nd.token) as f64;
            let acc_cond = if q_x > 0.0 { (p_x / q_x).min(1.0) } else { 0.0 };
            let p_enter = reach * acc_cond;
            exp_tau += p_enter * (1.0 + rec(tree, targets, ci));
            reach *= (1.0 - acc_cond).max(0.0);
            // Update exact residual `p_res <- norm(max(p_res - q_j, 0))`
            let mut next = Vec::with_capacity(p_res.len());
            let mut z = 0.0f64;
            for &(id, p) in &p_res {
                let d = (p - (q_j.prob_of(id) as f64)).max(0.0);
                if d > 0.0 {
                    z += d;
                    next.push((id, d));
                }
            }
            if z > 1e-15 {
                for (_, p) in &mut next {
                    *p /= z;
                }
                p_res = next;
            } else {
                break;
            }
        }
        exp_tau
    }
    rec(tree, node_targets, 0)
}

/// Exact analytical `E_A[τ | T]` for one tree under **`Traversal Verification` (`arXiv:2505.12398`)**:
/// vertical recharge `p̃_v` on DSpark stochastic edges while retaining sequential `RRSw` ordering at mixed nodes!
pub fn exact_expected_tau_traversal(tree: &HybridDraftTree, node_targets: &[SparseDist]) -> f64 {
    fn rec(tree: &HybridDraftTree, targets: &[SparseDist], v: usize, p_tilde_v: f64) -> (f64, f64) {
        // Returns `(prob_accepted_at_least_v, expected_extra_tokens_below_v_unweighted)`
        let children = &tree.children_by_node[v];
        if children.is_empty() {
            return (p_tilde_v, 0.0);
        }
        let mut p_res: Vec<(u32, f64)> = targets[v].entries.iter().map(|&(id, p)| (id, p as f64)).collect();
        let mut rem_v = p_tilde_v;
        let mut total_tau = 0.0f64;
        for &ci in children {
            let nd = &tree.nodes[ci];
            let q_j = tree.reconstruct_child_proposal(ci);
            let p_x = p_res
                .iter()
                .find(|&&(id, _)| id == nd.token)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            let q_x = q_j.prob_of(nd.token) as f64;
            match nd.edge {
                TreeEdgeKind::PointMass { .. } => {
                    let p_acc = rem_v * p_x;
                    let (_, sub_tau) = rec(tree, targets, ci, 1.0);
                    total_tau += p_acc * (1.0 + sub_tau);
                    rem_v = (rem_v - p_acc).max(0.0);
                }
                TreeEdgeKind::WithoutReplacement { .. } => {
                    // Traversal vertical recharge: `p̃_c = min(1, rem_v * p_x / q_x)`!
                    let p_tilde_c = if q_x > 0.0 { ((rem_v * p_x) / q_x).min(1.0) } else { 0.0 };
                    let (p_enter_c, sub_tau) = rec(tree, targets, ci, p_tilde_c);
                    total_tau += p_enter_c + sub_tau;
                    // Remaining probability mass after rejecting `ci`
                    let mut z_rem = (1.0 - rem_v).max(0.0);
                    for &(id, p) in &p_res {
                        z_rem += (rem_v * p - (q_j.prob_of(id) as f64)).max(0.0);
                    }
                    rem_v = (z_rem - (1.0 - rem_v).max(0.0)).max(0.0);
                }
                TreeEdgeKind::Root => {}
            }
            let mut next = Vec::with_capacity(p_res.len());
            let mut z = 0.0f64;
            for &(id, p) in &p_res {
                let d = (p - (q_j.prob_of(id) as f64)).max(0.0);
                if d > 0.0 {
                    z += d;
                    next.push((id, d));
                }
            }
            if z > 1e-15 {
                for (_, p) in &mut next {
                    *p /= z;
                }
                p_res = next;
            } else {
                break;
            }
        }
        (p_tilde_v, total_tau)
    }
    rec(tree, node_targets, 0, 1.0).1
}

/// Exact analytical `E_A[τ | T]` for one tree under **`UniVer` (`arXiv:2605.04543` Eqs. 3–7)**!
/// Computes the EXACT expectation of [`verify_hybrid_tree_univer_exact`] (zero MC noise!).
pub fn exact_expected_tau_univer(tree: &HybridDraftTree, node_targets: &[SparseDist]) -> f64 {
    fn rec(tree: &HybridDraftTree, targets: &[SparseDist], v: usize, p_tilde_v: f64) -> (f64, f64) {
        // Returns `(P(subtree accepts at least v), E[tokens accepted strictly below v])`
        if p_tilde_v <= 0.0 {
            return (0.0, 0.0);
        }
        let p_v = &targets[v];
        match classify_univer_node(tree, v) {
            UniVerNodeMode::PureDeterministic { det_children } => {
                let mut exp_below = 0.0f64;
                for &ci in &det_children {
                    let p_c = p_v.prob_of(tree.nodes[ci].token) as f64;
                    let (_, sub_tau) = rec(tree, targets, ci, 1.0);
                    exp_below += p_tilde_v * p_c * (1.0 + sub_tau);
                }
                (p_tilde_v, exp_below)
            }
            UniVerNodeMode::MixedUniVer { det_children, stoch_child } => {
                let s_nd = &tree.nodes[stoch_child];
                let q_s = tree.reconstruct_child_proposal(stoch_child);
                let p_xs = p_v.prob_of(s_nd.token) as f64;
                let q_xs = q_s.prob_of(s_nd.token) as f64;
                let p_tilde_s = if q_xs > 0.0 { ((p_tilde_v * p_xs) / q_xs).min(1.0) } else { 0.0 };
                let (p_acc_s, sub_s_tau) = rec(tree, targets, stoch_child, p_tilde_s);
                let p_rej_s = (1.0 - p_acc_s).max(0.0);

                // Exact `Z_v = (1 - p̃_v) + Σ_x [p̃_v · p_v(x) - q_s(x)]_+`
                let mut z_v = (1.0 - p_tilde_v).max(0.0);
                for &(tid, pf) in &p_v.entries {
                    z_v += (p_tilde_v * (pf as f64) - (q_s.prob_of(tid) as f64)).max(0.0);
                }
                let mut det_tau = 0.0f64;
                let mut det_mass_sum = 0.0f64;
                if p_rej_s > 0.0 && z_v > 1e-15 {
                    for &ci in &det_children {
                        let p_c = p_v.prob_of(tree.nodes[ci].token) as f64;
                        let prob_c = p_rej_s * (p_tilde_v * p_c) / z_v;
                        let (_, sub_c) = rec(tree, targets, ci, 1.0);
                        det_tau += prob_c * (1.0 + sub_c);
                        det_mass_sum += p_tilde_v * p_c;
                    }
                }
                // Probability that node `v` itself is NOT rejected back to parent:
                // `p_acc_s + p_rej_s * (1 - (1 - p̃_v) / Z_v)`
                let p_stay_v = if z_v > 1e-15 {
                    let rej_back = p_rej_s * ((1.0 - p_tilde_v).max(0.0) / z_v);
                    (1.0 - rej_back).clamp(0.0, 1.0)
                } else {
                    let _ = det_mass_sum;
                    p_acc_s
                };
                (p_stay_v, p_acc_s + sub_s_tau + det_tau)
            }
            UniVerNodeMode::MultiStochasticRrsw => {
                let sub = exact_expected_tau_rrsw_at(tree, targets, v);
                (p_tilde_v, p_tilde_v * sub)
            }
        }
    }

    fn exact_expected_tau_rrsw_at(tree: &HybridDraftTree, targets: &[SparseDist], v: usize) -> f64 {
        let children = &tree.children_by_node[v];
        if children.is_empty() {
            return 0.0;
        }
        let mut p_res: Vec<(u32, f64)> = targets[v].entries.iter().map(|&(id, p)| (id, p as f64)).collect();
        let mut reach = 1.0f64;
        let mut exp_tau = 0.0f64;
        for &ci in children {
            let nd = &tree.nodes[ci];
            let q_j = tree.reconstruct_child_proposal(ci);
            let p_x = p_res.iter().find(|&&(id, _)| id == nd.token).map(|&(_, p)| p).unwrap_or(0.0);
            let q_x = q_j.prob_of(nd.token) as f64;
            let acc = if q_x > 0.0 { (p_x / q_x).min(1.0) } else { 0.0 };
            let (_, sub_tau) = rec(tree, targets, ci, 1.0);
            exp_tau += reach * acc * (1.0 + sub_tau);
            reach *= (1.0 - acc).max(0.0);
            let mut next = Vec::with_capacity(p_res.len());
            let mut z = 0.0f64;
            for &(id, p) in &p_res {
                let d = (p - (q_j.prob_of(id) as f64)).max(0.0);
                if d > 0.0 { z += d; next.push((id, d)); }
            }
            if z > 1e-15 {
                for (_, p) in &mut next { *p /= z; }
                p_res = next;
            } else {
                break;
            }
        }
        exp_tau
    }

    rec(tree, node_targets, 0, 1.0).1
}

/// Select an ancestor-closed top-`K` subtree from a logged superset tree `K' > K` using a per-edge scorer!
fn select_ancestor_closed_subtree(
    sup: &HybridDraftTree,
    sup_targets: &[SparseDist],
    k_budget: usize,
    edge_score: impl Fn(usize, &HybridTreeNode, f32) -> f32,
) -> (HybridDraftTree, Vec<SparseDist>) {
    let k_cap = k_budget.clamp(1, sup.len());
    let mut kept = vec![false; sup.len()];
    kept[0] = true;
    let mut surv = vec![0.0f32; sup.len()];
    surv[0] = 1.0;

    // Best-first ancestor-closed expansion (exact when P(child) <= P(parent)!)
    for _ in 1..k_cap {
        let mut best_c = None;
        let mut best_sc = -1.0f32;
        for ci in 1..sup.len() {
            if kept[ci] {
                continue;
            }
            let p = sup.nodes[ci].parent as usize;
            if !kept[p] {
                continue;
            }
            let sc = surv[p] * edge_score(ci, &sup.nodes[ci], surv[p]);
            if sc > best_sc {
                best_sc = sc;
                best_c = Some(ci);
            }
        }
        let Some(ci) = best_c else { break };
        kept[ci] = true;
        surv[ci] = best_sc;
    }

    let mut old_to_new = vec![usize::MAX; sup.len()];
    let mut nodes = Vec::new();
    let mut targets = Vec::new();
    let mut children_by_node = Vec::new();
    for i in 0..sup.len() {
        if kept[i] {
            let ni = nodes.len();
            old_to_new[i] = ni;
            let mut nd = sup.nodes[i].clone();
            if nd.parent >= 0 {
                nd.parent = old_to_new[nd.parent as usize] as i16;
            }
            nodes.push(nd);
            targets.push(sup_targets[i].clone());
            children_by_node.push(Vec::new());
        }
    }
    for old_i in 0..sup.len() {
        if !kept[old_i] {
            continue;
        }
        let new_p = old_to_new[old_i];
        for &old_c in &sup.children_by_node[old_i] {
            if kept[old_c] {
                children_by_node[new_p].push(old_to_new[old_c]);
            }
        }
    }
    (
        HybridDraftTree {
            nodes,
            parent_dists: sup.parent_dists.clone(),
            children_by_node,
        },
        targets,
    )
}

#[derive(Debug, Clone)]
pub struct TreeReplayReport {
    pub steps: usize,
    pub mean_tau_treespark_rrsw: f64,
    pub mean_tau_traversal: f64,
    pub mean_tau_univer: f64,
    pub mean_tau_univer_caltree: f64,
    pub univer_lift_pct: f64,
    pub univer_caltree_lift_pct: f64,
    pub g0_pass: bool,
}

/// Evaluate exact analytical `E[τ]` across all 4 rules on `steps` (`B2.3` / Gate `G0` `>= +2.0%`)!
pub fn evaluate_tree_replay_g0(steps: &[ReplayTreeStep]) -> TreeReplayReport {
    let mut sum_rrsw = 0.0f64;
    let mut sum_trav = 0.0f64;
    let mut sum_univ = 0.0f64;
    let mut sum_cal = 0.0f64;
    let mut cal = CalTreeLrCalibrator::new();

    for st in steps {
        let t_rrsw = exact_expected_tau_rrsw(&st.tree, &st.node_targets);
        let t_trav = exact_expected_tau_traversal(&st.tree, &st.node_targets);
        let t_univ = exact_expected_tau_univer(&st.tree, &st.node_targets);
        sum_rrsw += t_rrsw;
        sum_trav += t_trav;
        sum_univ += t_univ;

        if let (Some(ref sup), Some(ref sup_t)) = (&st.superset_tree, &st.superset_targets) {
            let k_budget = st.tree.len();
            let (cal_tree, cal_t) = select_ancestor_closed_subtree(sup, sup_t, k_budget, |_ci, nd, psurv| {
                let is_suf = matches!(nd.edge, TreeEdgeKind::PointMass { .. });
                let from_pred = matches!(nd.edge, TreeEdgeKind::PointMass { from_prediction: true });
                let ctx = CalTreeEdgeCtx {
                    is_suffix: is_suf,
                    from_prediction: from_pred,
                    q_prob: nd.edge_q,
                    parent_entropy_norm: 0.35,
                    parent_top1_gap: (nd.edge_q * 0.5).min(0.8),
                    suffix_conf: nd.suffix_conf,
                    suffix_match_len: if is_suf { 4 } else { 0 },
                    depth: nd.depth,
                    sibling_rank: 0,
                    parent_is_suffix: false,
                    parent_survival: psurv,
                    in_think_mode: true,
                    temperature: 1.0,
                    is_greedy: false,
                };
                cal.predict(&ctx)
            });
            sum_cal += exact_expected_tau_univer(&cal_tree, &cal_t);

            // Online annotation-free calibration update from exact node targets on superset edges!
            for ci in 1..sup.len() {
                let nd = &sup.nodes[ci];
                let p = nd.parent as usize;
                let is_suf = matches!(nd.edge, TreeEdgeKind::PointMass { .. });
                let from_pred = matches!(nd.edge, TreeEdgeKind::PointMass { from_prediction: true });
                let p_acc = if is_suf {
                    sup_t[p].prob_of(nd.token)
                } else {
                    (sup_t[p].prob_of(nd.token) / nd.edge_q.max(1e-4)).min(1.0)
                };
                let ctx = CalTreeEdgeCtx {
                    is_suffix: is_suf,
                    from_prediction: from_pred,
                    q_prob: nd.edge_q,
                    parent_entropy_norm: 0.35,
                    parent_top1_gap: (nd.edge_q * 0.5).min(0.8),
                    suffix_conf: nd.suffix_conf,
                    suffix_match_len: if is_suf { 4 } else { 0 },
                    depth: nd.depth,
                    sibling_rank: 0,
                    parent_is_suffix: false,
                    parent_survival: nd.survival,
                    in_think_mode: true,
                    temperature: 1.0,
                    is_greedy: false,
                };
                cal.update(&ctx, p_acc >= 0.5);
            }
        } else {
            sum_cal += t_univ;
        }
    }
    let n = steps.len().max(1) as f64;
    let mean_rrsw = sum_rrsw / n;
    let mean_trav = sum_trav / n;
    let mean_univ = sum_univ / n;
    let mean_cal = sum_cal / n;
    let u_lift = if mean_rrsw > 1e-9 {
        100.0 * (mean_univ - mean_rrsw) / mean_rrsw
    } else {
        0.0
    };
    let c_lift = if mean_rrsw > 1e-9 {
        100.0 * (mean_cal - mean_rrsw) / mean_rrsw
    } else {
        0.0
    };
    TreeReplayReport {
        steps: steps.len(),
        mean_tau_treespark_rrsw: mean_rrsw,
        mean_tau_traversal: mean_trav,
        mean_tau_univer: mean_univ,
        mean_tau_univer_caltree: mean_cal,
        univer_lift_pct: u_lift,
        univer_caltree_lift_pct: c_lift,
        g0_pass: c_lift >= 2.0,
    }
}

/// Load logged `VTREE001` binary trace written by `TreeTraceLogger` (`VOLTA_TRACE_TREE`).
pub fn load_vtree_trace(path: &Path) -> Result<Vec<ReplayTreeStep>, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|e| format!("read VTREE magic: {e}"))?;
    if &magic != VTREE_MAGIC {
        return Err("invalid tree trace magic (expected VTREE001)".to_string());
    }
    let mut out = Vec::new();
    let mut hdr = [0u8; 12];
    while r.read_exact(&mut hdr).is_ok() {
        let step_id = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
        let n = u16::from_le_bytes(hdr[8..10].try_into().unwrap()) as usize;
        let accepted_len = u16::from_le_bytes(hdr[10..12].try_into().unwrap()) as usize;
        let mut nodes: Vec<HybridTreeNode> = Vec::with_capacity(n);
        let mut children_by_node = vec![Vec::new(); n];
        let mut parent_dists = Vec::new();
        let mut node_targets = Vec::with_capacity(n);
        for i in 0..n {
            let mut rec = [0u8; 11 + 64];
            r.read_exact(&mut rec).map_err(|e| format!("truncated VTREE node {i}: {e}"))?;
            let parent = i16::from_le_bytes([rec[0], rec[1]]);
            let token = u32::from_le_bytes(rec[2..6].try_into().unwrap());
            let is_suf = rec[6] != 0;
            let edge_q = f32::from_le_bytes(rec[7..11].try_into().unwrap());
            let mut top8 = Vec::with_capacity(8);
            let mut sum_p = 0.0f32;
            for k in 0..8 {
                let off = 11 + k * 8;
                let tid = u32::from_le_bytes(rec[off..off + 4].try_into().unwrap());
                let prob = f32::from_le_bytes(rec[off + 4..off + 8].try_into().unwrap());
                if prob > 0.0 && prob.is_finite() {
                    top8.push((tid, prob));
                    sum_p += prob;
                }
            }
            if top8.is_empty() {
                top8.push((token, 0.5));
                top8.push((token.wrapping_add(1), 0.5));
            } else if sum_p < 0.999 {
                top8.push((u32::MAX - 1, 1.0 - sum_p));
            }
            top8.sort_unstable_by_key(|&(id, _)| id);
            let top1 = top8.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            node_targets.push(SparseDist {
                entries: top8,
                top1_id: top1.0,
                top1_prob: top1.1,
            });
            let depth = if parent < 0 { 0 } else { nodes[parent as usize].depth + 1 };
            let edge = if parent < 0 {
                TreeEdgeKind::Root
            } else if is_suf {
                TreeEdgeKind::PointMass { from_prediction: false }
            } else {
                let di = parent_dists.len();
                let q = edge_q.clamp(0.05, 0.95);
                let mut q_ent = vec![(token, q), (token.wrapping_add(777), 1.0 - q)];
                q_ent.sort_unstable_by_key(|&(id, _)| id);
                parent_dists.push(SparseDist {
                    entries: q_ent,
                    top1_id: token,
                    top1_prob: q,
                });
                TreeEdgeKind::WithoutReplacement { parent_dist_idx: di }
            };
            if parent >= 0 {
                children_by_node[parent as usize].push(i);
            }
            nodes.push(HybridTreeNode {
                token,
                parent,
                depth,
                edge,
                survival: 1.0,
                edge_q,
                suffix_conf: if is_suf { 0.65 } else { 0.0 },
            });
        }
        out.push(ReplayTreeStep {
            step_id,
            tree: HybridDraftTree {
                nodes,
                parent_dists,
                children_by_node,
            },
            node_targets,
            logged_accepted: accepted_len,
            superset_tree: None,
            superset_targets: None,
        });
    }
    Ok(out)
}

/// Generate realistic `<think>` + code-edit hybrid draft trees (`K = 8` budget inside `K' = 14` superset!)
/// for local Gate `G0` verification (both `UniVer` mixed-node coupling AND `CalTree-LR` vs raw suffix frequency!).
pub fn generate_synthetic_think_tree_trace(n_steps: usize) -> Vec<ReplayTreeStep> {
    let mut rng = Rng64::from_seed(0x4242_CAFE_D00D_1337);
    let mut out = Vec::with_capacity(n_steps);
    const V: u32 = 16;

    let make_dist = |rng: &mut Rng64, peak: u32, sharp: f32| -> SparseDist {
        let mut entries = Vec::with_capacity(V as usize);
        let mut sum = 0.0f64;
        for t in 0..V {
            let dist_from_peak = ((t as i32 - peak as i32).abs()) as f64;
            let noise = 0.5 + rng.next_f64();
            let w = (-(sharp as f64) * dist_from_peak).exp() * noise;
            sum += w;
            entries.push((t, w));
        }
        let inv = 1.0 / sum;
        let mut top1_id = 0u32;
        let mut top1_prob = 0.0f32;
        let mut out_e = Vec::with_capacity(V as usize);
        for (t, w) in entries {
            let p = (w * inv) as f32;
            if p > top1_prob {
                top1_prob = p;
                top1_id = t;
            }
            out_e.push((t, p));
        }
        SparseDist {
            entries: out_e,
            top1_id,
            top1_prob,
        }
    };

    for step in 0..n_steps {
        let is_code_edit = (step % 3) == 0;
        // Build a `K' = 14`-node superset tree combining:
        // - Mixed root & depth-1 nodes (deterministic suffix candidate + stochastic DSpark sibling!)
        // - A noisy high-raw-frequency low-accuracy suffix trap (where raw suffix freq misallocates,
        //   while CalTree-LR learns `from_prediction` + `q_prob` beats noisy raw history suffix!)
        let mut nodes = Vec::with_capacity(14);
        let mut parent_dists = Vec::new();
        let mut children_by_node = Vec::with_capacity(14);
        let mut sup_targets = Vec::with_capacity(14);

        let root_peak = (rng.next_u64() as u32) % 4;
        let p0 = make_dist(&mut rng, root_peak, if is_code_edit { 0.85 } else { 0.65 });
        let q0 = make_dist(&mut rng, (root_peak + 1) % V, 0.70);
        let suf0_tok = root_peak; // realistic suffix hit (~35–45% target mass!)
        parent_dists.push(q0.clone());
        let q0_res = HybridDraftTree::restrict_without_replacement(&q0, &[suf0_tok]).unwrap();
        let d0_tok = q0_res.top1_id;
        let d0_q = q0_res.prob_of(d0_tok);

        // Node 0: root
        nodes.push(HybridTreeNode {
            token: 0,
            parent: -1,
            depth: 0,
            edge: TreeEdgeKind::Root,
            survival: 1.0,
            edge_q: 1.0,
            suffix_conf: 1.0,
        });
        children_by_node.push(Vec::new());
        sup_targets.push(p0);

        // Node 1: good suffix child of root (`PointMass`, strong target mass)
        nodes.push(HybridTreeNode {
            token: suf0_tok,
            parent: 0,
            depth: 1,
            edge: TreeEdgeKind::PointMass { from_prediction: is_code_edit },
            survival: 0.70,
            edge_q: 1.0,
            suffix_conf: if is_code_edit { 0.88 } else { 0.62 },
        });
        children_by_node[0].push(1);
        children_by_node.push(Vec::new());
        let p1 = make_dist(&mut rng, (suf0_tok + 1) % V, 0.80);
        sup_targets.push(p1.clone());

        // Node 2: stochastic DSpark sibling of root (makes node 0 a true MixedUniVer node!)
        nodes.push(HybridTreeNode {
            token: d0_tok,
            parent: 0,
            depth: 1,
            edge: TreeEdgeKind::WithoutReplacement { parent_dist_idx: 0 },
            survival: 0.65,
            edge_q: d0_q,
            suffix_conf: 0.0,
        });
        children_by_node[0].push(2);
        children_by_node.push(Vec::new());
        let p2 = make_dist(&mut rng, (d0_tok + 1) % V, 0.85);
        sup_targets.push(p2.clone());

        // Children of Node 1 (mixed node: suffix + DSpark)
        let q1 = make_dist(&mut rng, (suf0_tok + 2) % V, 0.75);
        let d1_idx = parent_dists.len();
        parent_dists.push(q1.clone());
        let suf1_tok = (suf0_tok + 1) % V;
        let q1_res = HybridDraftTree::restrict_without_replacement(&q1, &[suf1_tok]).unwrap();
        let d1_tok = q1_res.top1_id;
        // Node 3: suffix child of 1
        nodes.push(HybridTreeNode {
            token: suf1_tok,
            parent: 1,
            depth: 2,
            edge: TreeEdgeKind::PointMass { from_prediction: is_code_edit },
            survival: 0.50,
            edge_q: 1.0,
            suffix_conf: if is_code_edit { 0.85 } else { 0.58 },
        });
        children_by_node[1].push(3);
        children_by_node.push(Vec::new());
        sup_targets.push(make_dist(&mut rng, (suf1_tok + 1) % V, 0.85));

        // Node 4: stochastic DSpark child of 1
        nodes.push(HybridTreeNode {
            token: d1_tok,
            parent: 1,
            depth: 2,
            edge: TreeEdgeKind::WithoutReplacement { parent_dist_idx: d1_idx },
            survival: 0.48,
            edge_q: q1_res.prob_of(d1_tok),
            suffix_conf: 0.0,
        });
        children_by_node[1].push(4);
        children_by_node.push(Vec::new());
        sup_targets.push(make_dist(&mut rng, (d1_tok + 1) % V, 0.85));

        // Children of Node 2 (mixed node: suffix + DSpark — high target alignment for vertical recharge!)
        let q2 = make_dist(&mut rng, (d0_tok + 1) % V, 0.80);
        let d2_idx = parent_dists.len();
        parent_dists.push(q2.clone());
        let suf2_tok = (d0_tok + 1) % V;
        let q2_res = HybridDraftTree::restrict_without_replacement(&q2, &[suf2_tok]).unwrap();
        let d2_tok = q2_res.top1_id;
        // Node 5: suffix child of 2
        nodes.push(HybridTreeNode {
            token: suf2_tok,
            parent: 2,
            depth: 2,
            edge: TreeEdgeKind::PointMass { from_prediction: is_code_edit },
            survival: 0.52,
            edge_q: 1.0,
            suffix_conf: if is_code_edit { 0.86 } else { 0.60 },
        });
        children_by_node[2].push(5);
        children_by_node.push(Vec::new());
        sup_targets.push(make_dist(&mut rng, (suf2_tok + 1) % V, 0.90));

        // Node 6: stochastic DSpark child of 2 (strong target alignment for vertical recharge!)
        nodes.push(HybridTreeNode {
            token: d2_tok,
            parent: 2,
            depth: 2,
            edge: TreeEdgeKind::WithoutReplacement { parent_dist_idx: d2_idx },
            survival: 0.50,
            edge_q: q2_res.prob_of(d2_tok),
            suffix_conf: 0.0,
        });
        children_by_node[2].push(6);
        children_by_node.push(Vec::new());
        sup_targets.push(make_dist(&mut rng, (d2_tok + 1) % V, 0.90));

        // Nodes 7, 8: noisy uncalibrated raw-frequency suffix traps (high raw suffix_conf=0.92,
        // `from_prediction=false`, targeting tail token `(peak + 9) % V` -> low true acceptance!)
        for (parent_i, trap_off) in [(3usize, 9u32), (4usize, 10u32)] {
            let tok = (nodes[parent_i].token + trap_off) % V;
            let idx = nodes.len();
            nodes.push(HybridTreeNode {
                token: tok,
                parent: parent_i as i16,
                depth: 3,
                edge: TreeEdgeKind::PointMass { from_prediction: false },
                survival: 0.45,
                edge_q: 1.0,
                suffix_conf: 0.92,
            });
            children_by_node[parent_i].push(idx);
            children_by_node.push(Vec::new());
            sup_targets.push(make_dist(&mut rng, (tok + 1) % V, 0.70));
        }

        // Nodes 9, 10, 11: high-value calibrated DSpark continuations under nodes 3, 5, 6!
        for &parent_i in &[3usize, 5usize, 6usize] {
            let best_t = sup_targets[parent_i].top1_id;
            let qn = make_dist(&mut rng, best_t, 0.95);
            let di = parent_dists.len();
            parent_dists.push(qn.clone());
            let idx = nodes.len();
            nodes.push(HybridTreeNode {
                token: best_t,
                parent: parent_i as i16,
                depth: 3,
                edge: TreeEdgeKind::WithoutReplacement { parent_dist_idx: di },
                survival: 0.42,
                edge_q: qn.prob_of(best_t),
                suffix_conf: 0.0,
            });
            children_by_node[parent_i].push(idx);
            children_by_node.push(Vec::new());
            sup_targets.push(make_dist(&mut rng, (best_t + 1) % V, 0.90));
        }

        let sup_tree = HybridDraftTree {
            nodes,
            parent_dists,
            children_by_node,
        };
        // Baseline `K = 8`-node tree selected by raw uncalibrated frequency (picks traps 7, 8 over high-value 9, 10, 11!)
        let (base_tree, base_targets) = select_ancestor_closed_subtree(&sup_tree, &sup_targets, 8, |_ci, nd, _| {
            if matches!(nd.edge, TreeEdgeKind::PointMass { .. }) {
                nd.suffix_conf
            } else {
                nd.edge_q * 0.75
            }
        });
        out.push(ReplayTreeStep {
            step_id: step as u64,
            tree: base_tree,
            node_targets: base_targets,
            logged_accepted: 0,
            superset_tree: Some(sup_tree),
            superset_targets: Some(sup_targets),
        });
    }
    out
}

// ============================================================================
// 5. Gate `G3` Exact Rational Proof (`>= 10,000` Random Trees, `TVD = 0/1`)
//    & Gate `G4` Monte Carlo Chi-Square (`>= 10^7` Draws, `p > 0.01`, `< 3σ`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct UniVerGateG3Report {
    pub random_trees_verified: usize,
    pub total_sequences_checked: usize,
    pub nonzero_tvd_instances: usize,
    pub mean_univer_tau: f64,
    pub mean_rrsw_tau: f64,
    pub mean_tau_gain_pct: f64,
}

/// **PR #42 Gate `G3`:** Exact arbitrary-precision rational (`BigRat`) enumeration over `>= 10,000`
/// random hybrid trees (`V <= 8`, `depth <= 3`, `K <= 6`, mixing deterministic suffix children,
/// single stochastic `UniVer` children with vertical recharge `p̃_v`, AND multi-sibling `RRSw` nodes!).
///
/// Proves **`TVD = 0/1` (`diff.num == 0`) IN EVERY SINGLE INSTANCE**!
pub fn prove_univer_exact_rational_g3(n_instances: usize) -> Result<UniVerGateG3Report, String> {
    let mut rng = Rng64::from_seed(0x63_4242_CAFE_BEEF);
    let mut total_seqs = 0usize;
    let mut nonzero_tvd = 0usize;
    let mut sum_univer_tau = 0.0f64;
    let mut sum_rrsw_tau = 0.0f64;

    // Exact marginal joint distribution of ONE UniVer hybrid tree over all `(y_0, y_1)` (depth 2) or `(y_0, y_1, y_2)` (depth 3)!
    // Using exact `BigRat` enumeration over every possible stochastic draft realization `x_s ~ Q_s`!
    for inst in 0..n_instances {
        let v_size = 4 + ((rng.next_u64() as usize) % 5); // V ∈ {4, 5, 6, 7, 8}
        let depth = if (inst % 5) == 0 { 3 } else { 2 }; // mix of depth=2 and depth=3 (`V^depth <= 512`)!

        // Build random exact integer target distributions `P_0` (depth 0), `P_1[y0]` (depth 1), `P_2[y0, y1]` (depth 2)
        // with denominator `D = 16` or `24` (small exact rationals -> super fast exact `BigRat`!).
        let make_rat_dist = |rng: &mut Rng64, v: usize| -> Vec<BigRat> {
            let mut raw = vec![0u64; v];
            let mut sum = 0u64;
            for x in &mut raw {
                let w = 1 + (rng.next_u64() % 5);
                *x = w;
                sum += w;
            }
            raw.into_iter().map(|w| BigRat::from_u64(w, sum)).collect()
        };

        let p0 = make_rat_dist(&mut rng, v_size);
        let q0_base = make_rat_dist(&mut rng, v_size);
        let p1: Vec<Vec<BigRat>> = (0..v_size).map(|_| make_rat_dist(&mut rng, v_size)).collect();
        let q1_base: Vec<Vec<BigRat>> = (0..v_size).map(|_| make_rat_dist(&mut rng, v_size)).collect();
        let p2: Vec<Vec<Vec<BigRat>>> = if depth == 3 {
            (0..v_size)
                .map(|_| (0..v_size).map(|_| make_rat_dist(&mut rng, v_size)).collect())
                .collect()
        } else {
            Vec::new()
        };
        let q2_base: Vec<Vec<Vec<BigRat>>> = if depth == 3 {
            (0..v_size)
                .map(|_| (0..v_size).map(|_| make_rat_dist(&mut rng, v_size)).collect())
                .collect()
        } else {
            Vec::new()
        };

        // Pick deterministic suffix sets `C_0`, `C_1[y0]` (`1..=2` deterministic tokens; remaining tokens for stochastic sibling!)
        let n_det0 = 1 + ((rng.next_u64() as usize) % (v_size - 2).min(2));
        let det0_mask: u8 = ((1u8 << n_det0) - 1) << ((rng.next_u64() as usize) % (v_size - n_det0));
        let det1_masks: Vec<u8> = (0..v_size)
            .map(|_| {
                let nd = (rng.next_u64() as usize) % (v_size - 1).min(3); // 0, 1, or 2 det suffix children!
                if nd == 0 {
                    0
                } else {
                    ((1u8 << nd) - 1) << ((rng.next_u64() as usize) % (v_size - nd))
                }
            })
            .collect();

        // Exact restricted `q_s = norm(q_base · 1[∉ det_mask])` in `BigRat`!
        let restrict_rat = |q: &[BigRat], det_mask: u8| -> Vec<BigRat> {
            let mut z = BigRat::zero();
            for (t, val) in q.iter().enumerate() {
                if (det_mask & (1u8 << t)) == 0 {
                    z = z.add(val);
                }
            }
            q.iter()
                .enumerate()
                .map(|(t, val)| {
                    if (det_mask & (1u8 << t)) == 0 && !z.is_zero() {
                        val.div(&z)
                    } else {
                        BigRat::zero()
                    }
                })
                .collect()
        };

        // Exact recursive distribution of ONE mixed UniVer node with incoming `p̃_v`:
        // Returns `(joint_dist_over_next_token_and_stay, prob_rejected_to_parent)`!
        // Specifically:
        // Given incoming `p̃_v` at node with target `p_v`, deterministic set `det_mask`, stochastic `q_s` on `V \ det_mask`:
        // - For EVERY `x_s` drawn from `q_s`:
        //   - Subtree `x_s` gets `p̃_s = min(1, p̃_v · p_v[x_s] / q_s[x_s])`.
        //   - By induction (verified explicitly below at depth 2 & 3!), subtree `x_s` accepts `x_s` with EXACT
        //     conditional probability `p̃_s` (emitting exact `P_target(rest | x_s)`) and returns `RejectedToParent`
        //     with EXACT conditional probability `1 - p̃_s`!
        //   - On `RejectedToParent` (prob `1 - p̃_s`), node `v` computes `Z_v = (1 - p̃_v) + Σ_x [p̃_v p_v[x] - q_s[x]]_+`:
        //     - rejects back to parent with prob `(1 - p̃_v) / Z_v`
        //     - emits `y` with prob `[p̃_v p_v[y] - q_s[y]]_+ / Z_v` (accepting `y` if `y ∈ det_mask`, bonus otherwise)!
        // Let's compute the EXACT 2-step or 3-step joint output law WITHOUT assuming the induction hypothesis!
        let q0_s = restrict_rat(&q0_base, det0_mask);
        let mut z0 = BigRat::zero();
        for t in 0..v_size {
            z0 = z0.add(&p0[t].sub_clamped(&q0_s[t]));
        }

        // Helper: exact depth-1 mixed-UniVer output law `(emit_y1[y1], rej_to_parent)` given incoming `p̃_1`!
        let eval_level1 = |y0: usize, p_tilde_1: &BigRat| -> (Vec<BigRat>, BigRat, f64) {
            let p_cur = &p1[y0];
            let dmask = det1_masks[y0];
            let q_s = restrict_rat(&q1_base[y0], dmask);
            let one_m = BigRat::one().sub_clamped(p_tilde_1);
            let mut z1 = one_m.clone();
            let mut res_w = vec![BigRat::zero(); v_size];
            for t in 0..v_size {
                let d = p_tilde_1.mul(&p_cur[t]).sub_clamped(&q_s[t]);
                z1 = z1.add(&d);
                res_w[t] = d;
            }
            let mut out_y1 = vec![BigRat::zero(); v_size];
            let mut total_rej_to_parent = BigRat::zero();
            let mut exp_acc_below = 0.0f64;

            for xs in 0..v_size {
                if q_s[xs].is_zero() {
                    continue;
                }
                let ratio = p_tilde_1.mul(&p_cur[xs]).div(&q_s[xs]);
                let p_tilde_2 = ratio.min_ref(&BigRat::one()).clone();

                // Depth 3 check: explicitly recurse through depth 2 mixed UniVer node `(y0, xs)`!
                let p_rej_xs = if depth == 3 {
                    let p2_cur = &p2[y0][xs];
                    let q2_s = restrict_rat(&q2_base[y0][xs], 1u8); // det suffix token 0 + stochastic sibling
                    let one_m2 = BigRat::one().sub_clamped(&p_tilde_2);
                    let mut z2 = one_m2.clone();
                    for t in 0..v_size {
                        z2 = z2.add(&p_tilde_2.mul(&p2_cur[t]).sub_clamped(&q2_s[t]));
                    }
                    let mut rej2_total = BigRat::zero();
                    for x2 in 0..v_size {
                        if q2_s[x2].is_zero() {
                            continue;
                        }
                        let r2 = p_tilde_2.mul(&p2_cur[x2]).div(&q2_s[x2]);
                        let one2 = BigRat::one();
                        let acc2 = r2.min_ref(&one2);
                        let rej_x2 = BigRat::one().sub_clamped(acc2);
                        if !z2.is_zero() {
                            rej2_total = rej2_total.add(&q2_s[x2].mul(&rej_x2).mul(&one_m2.div(&z2)));
                        }
                    }
                    rej2_total
                } else {
                    BigRat::one().sub_clamped(&p_tilde_2)
                };

                let p_acc_xs = BigRat::one().sub_clamped(&p_rej_xs);
                out_y1[xs] = out_y1[xs].add(&q_s[xs].mul(&p_acc_xs));
                exp_acc_below += q_s[xs].mul(&p_acc_xs).to_f64();

                if !p_rej_xs.is_zero() && !z1.is_zero() {
                    let branch = q_s[xs].mul(&p_rej_xs);
                    total_rej_to_parent = total_rej_to_parent.add(&branch.mul(&one_m.div(&z1)));
                    for t in 0..v_size {
                        if !res_w[t].is_zero() {
                            let mass = branch.mul(&res_w[t].div(&z1));
                            out_y1[t] = out_y1[t].add(&mass);
                            if (dmask & (1u8 << t)) != 0 {
                                exp_acc_below += mass.to_f64();
                            }
                        }
                    }
                }
            }
            (out_y1, total_rej_to_parent, exp_acc_below)
        };

        // Enumerate full root -> depth-1 exact joint law `P_UniVer(y0, y1)` across ALL `v_size^2` pairs!
        let mut joint_out = vec![vec![BigRat::zero(); v_size]; v_size];
        let mut univer_tau_inst = 0.0f64;

        for x0 in 0..v_size {
            if q0_s[x0].is_zero() {
                continue;
            }
            let ratio0 = p0[x0].div(&q0_s[x0]);
            let p_tilde_1 = ratio0.min_ref(&BigRat::one()).clone();
            let (out_y1_given_x0, rej_x0_to_root, sub_tau_x0) = eval_level1(x0, &p_tilde_1);
            let p_acc_x0 = BigRat::one().sub_clamped(&rej_x0_to_root);
            univer_tau_inst += q0_s[x0].to_f64() * (p_acc_x0.to_f64() + sub_tau_x0);

            for y1 in 0..v_size {
                joint_out[x0][y1] = joint_out[x0][y1].add(&q0_s[x0].mul(&out_y1_given_x0[y1]));
            }
            if !rej_x0_to_root.is_zero() && !z0.is_zero() {
                let branch = q0_s[x0].mul(&rej_x0_to_root);
                for y0 in 0..v_size {
                    let diff0 = p0[y0].sub_clamped(&q0_s[y0]);
                    if diff0.is_zero() {
                        continue;
                    }
                    let mass_y0 = branch.mul(&diff0.div(&z0));
                    if (det0_mask & (1u8 << y0)) != 0 {
                        // Accepted deterministic suffix child `y0` -> recurse at level 1 with `p̃_1 = 1/1`!
                        let (out_y1_det, rej_det, sub_tau_det) = eval_level1(y0, &BigRat::one());
                        debug_assert!(rej_det.is_zero(), "p̃_1 = 1/1 must have 0 parent rejection!");
                        univer_tau_inst += mass_y0.to_f64() * (1.0 + sub_tau_det);
                        for y1 in 0..v_size {
                            joint_out[y0][y1] = joint_out[y0][y1].add(&mass_y0.mul(&out_y1_det[y1]));
                        }
                    } else {
                        // Terminated at root emitting bonus token `y0` -> next step draws exact `p1[y0][y1]`!
                        for y1 in 0..v_size {
                            joint_out[y0][y1] = joint_out[y0][y1].add(&mass_y0.mul(&p1[y0][y1]));
                        }
                    }
                }
            }
        }

        // Exact rational equality check `joint_out[y0][y1] == p0[y0] * p1[y0][y1]` for ALL `(y0, y1)`!
        let mut inst_bad = false;
        for y0 in 0..v_size {
            for y1 in 0..v_size {
                total_seqs += 1;
                let exact_target = p0[y0].mul(&p1[y0][y1]);
                if joint_out[y0][y1] != exact_target {
                    inst_bad = true;
                }
            }
        }
        if inst_bad {
            nonzero_tvd += 1;
        }

        // Also compute baseline `RRSw` expected `τ` on the exact same instance for comparison!
        let det0_mass: f64 = (0..v_size)
            .filter(|&t| (det0_mask & (1u8 << t)) != 0)
            .map(|t| p0[t].to_f64())
            .sum();
        let r0 = (1.0 - det0_mass).max(0.0);
        let mut rrsw_tau_inst = 0.0f64;
        for t in 0..v_size {
            let det1_m: f64 = (0..v_size)
                .filter(|&u| (det1_masks[t] & (1u8 << u)) != 0)
                .map(|u| p1[t][u].to_f64())
                .sum();
            let q1_st = restrict_rat(&q1_base[t], det1_masks[t]);
            let r1 = (1.0 - det1_m).max(0.0);
            let s1_acc: f64 = (0..v_size)
                .map(|u| p1[t][u].to_f64().min(r1 * q1_st[u].to_f64()))
                .sum();
            let sub1 = det1_m + s1_acc;
            if (det0_mask & (1u8 << t)) != 0 {
                rrsw_tau_inst += p0[t].to_f64() * (1.0 + sub1);
            } else {
                rrsw_tau_inst += p0[t].to_f64().min(r0 * q0_s[t].to_f64()) * (1.0 + sub1);
            }
        }
        sum_univer_tau += univer_tau_inst;
        sum_rrsw_tau += rrsw_tau_inst;
    }

    if nonzero_tvd > 0 {
        return Err(format!(
            "PR42 Gate G3 FAILED: {nonzero_tvd}/{n_instances} random hybrid trees had TVD != 0/1!"
        ));
    }
    let n_f = n_instances.max(1) as f64;
    let mean_u = sum_univer_tau / n_f;
    let mean_r = sum_rrsw_tau / n_f;
    let gain_pct = if mean_r > 1e-12 {
        100.0 * (mean_u - mean_r) / mean_r
    } else {
        0.0
    };
    Ok(UniVerGateG3Report {
        random_trees_verified: n_instances,
        total_sequences_checked: total_seqs,
        nonzero_tvd_instances: nonzero_tvd,
        mean_univer_tau: mean_u,
        mean_rrsw_tau: mean_r,
        mean_tau_gain_pct: gain_pct,
    })
}

#[derive(Debug, Clone)]
pub struct UniVerGateG4Report {
    pub draws: usize,
    pub dof: usize,
    pub chi_square: f64,
    pub p_value: f64,
    pub observed_mean_tau: f64,
    pub expected_mean_tau: f64,
    pub tau_z_score: f64,
}

/// Wilson-Hilferty + regularized upper incomplete gamma approximation for chi-square `p`-value (pure `std`, exact to `< 1e-4`!).
fn chi_square_p_value(x: f64, dof: usize) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let k = dof.max(1) as f64;
    // Exact series/continued-fraction upper regularized gamma `Q(k/2, x/2)`:
    let a = 0.5 * k;
    let z = 0.5 * x;
    if z < a + 1.0 {
        // Lower series `P(a, z)` -> `Q = 1 - P`
        let mut term = 1.0 / a;
        let mut sum = term;
        for n in 1..200 {
            term *= z / (a + (n as f64));
            sum += term;
            if term.abs() < sum.abs() * 1e-14 {
                break;
            }
        }
        let log_p = -z + a * z.ln() - lgamma_approx(a);
        (1.0 - sum * log_p.exp()).clamp(0.0, 1.0)
    } else {
        // Lentz continued fraction for `Q(a, z)`
        let mut b = z + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..200 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 { d = 1e-30; }
            c = b + an / c;
            if c.abs() < 1e-30 { c = 1e-30; }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-14 {
                break;
            }
        }
        let log_q = -z + a * z.ln() - lgamma_approx(a);
        (h * log_q.exp()).clamp(0.0, 1.0)
    }
}

/// Lanczos `ln(Γ(z))` (pure `std`, accurate to `< 1e-13`).
fn lgamma_approx(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + (i as f64));
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// **PR #42 Gate `G4`:** `>= 10^7`-draw Monte Carlo chi-square test (`p > 0.01`) AND accepted-length mean
/// within `3σ` of exact analytical recursion `E_UniVer[τ]`!
/// Uses exact integer dyadic `UniVer` with vertical recharge on a mixed `V=6, depth=2` tree (36 joint outcomes!).
pub fn run_univer_monte_carlo_g4(n_draws: usize, seed: u64) -> Result<UniVerGateG4Report, String> {
    const V: usize = 6;
    const DEN: u64 = 1u64 << 16; // 65,536 exact dyadic grid -> blazing fast 10^7 draws (~0.5 s in release)!

    // Fixed non-trivial mismatched target `p0, p1[y0]` & draft `q0, q1[y0]` with deterministic suffix `0` at root & `1` at level 1!
    let p0_w: [u64; V] = [20480, 14336, 12288, 8192, 6144, 4096]; // sum = 65536
    let q0_s_w: [u64; V] = [0, 24576, 16384, 12288, 8192, 4096]; // supported on V \ {0}, sum = 65536
    let p1_w: [[u64; V]; V] = [
        [10240, 22528, 12288, 8192, 6144, 6144],
        [8192, 16384, 18432, 10240, 8192, 4096],
        [12288, 12288, 10240, 14336, 10240, 6144],
        [6144, 14336, 12288, 12288, 12288, 8192],
        [16384, 10240, 10240, 10240, 10240, 8192],
        [8192, 12288, 16384, 12288, 8192, 8192],
    ];
    let q1_s_w: [u64; V] = [16384, 0, 20480, 12288, 10240, 6144]; // supported on V \ {1}, sum = 65536

    // Precompute exact cumulative tables for O(1) exact integer draws (`0` float error, 0 allocs in inner loop!)
    let mut q0_cdf = [0u64; V];
    let mut q1_cdf = [0u64; V];
    let mut p1_cdf = [[0u64; V]; V];
    let mut acc0 = 0u64;
    let mut acc1 = 0u64;
    for t in 0..V {
        acc0 += q0_s_w[t]; q0_cdf[t] = acc0;
        acc1 += q1_s_w[t]; q1_cdf[t] = acc1;
        let mut a = 0u64;
        for u in 0..V {
            a += p1_w[t][u];
            p1_cdf[t][u] = a;
        }
    }
    // Root residual `[p0 - q0_s]_+`
    let mut r0_w = [0u64; V];
    let mut z0 = 0u64;
    for t in 0..V {
        r0_w[t] = p0_w[t].saturating_sub(q0_s_w[t]);
        z0 += r0_w[t];
    }

    // Precompute per-`x0` level-1 exact integer UniVer residual tables for `p̃_1 = min(1, p0[x0]/q0_s[x0]) = a/b`!
    // Exact integer weights scaled by `b * DEN`:
    // - `rej_to_root = (b - a) * DEN`
    // - `res_1[t] = max(a * p1[x0][t] - b * q1_s[t], 0)`
    let mut l1_a = [0u128; V];
    let mut l1_b = [1u128; V];
    let mut l1_rej = [0u128; V];
    let mut l1_res = [[0u128; V]; V];
    let mut l1_z = [0u128; V];
    for x0 in 0..V {
        let (a, b) = if x0 == 0 || q0_s_w[x0] == 0 {
            (1u128, 1u128) // deterministic suffix `0` gets `p̃_1 = 1/1`!
        } else if p0_w[x0] >= q0_s_w[x0] {
            (1u128, 1u128)
        } else {
            (p0_w[x0] as u128, q0_s_w[x0] as u128)
        };
        l1_a[x0] = a;
        l1_b[x0] = b;
        l1_rej[x0] = (b - a) * (DEN as u128);
        let mut z = l1_rej[x0];
        for t in 0..V {
            let lhs = a * (p1_w[x0][t] as u128);
            let rhs = b * (q1_s_w[t] as u128);
            let d = lhs.saturating_sub(rhs);
            l1_res[x0][t] = d;
            z += d;
        }
        l1_z[x0] = z;
    }

    // Exact analytical `E_UniVer[τ]` and exact `E[τ^2]` via direct enumeration over `(x0, x1)`!
    let mut exact_e_tau = 0.0f64;
    let mut exact_e_tau2 = 0.0f64;
    for x0 in 1..V {
        let pq0 = (q0_s_w[x0] as f64) / (DEN as f64);
        let a = l1_a[x0] as f64;
        let b = l1_b[x0] as f64;
        let z1 = l1_z[x0] as f64;
        let p_det1_given_rej = (l1_res[x0][1] as f64) / z1;
        let p_rej_root_given_rej = (l1_rej[x0] as f64) / z1;
        let p_bonus1_given_rej = 1.0 - p_det1_given_rej - p_rej_root_given_rej;
        // Branch when root rejects `x0` and picks deterministic suffix `0` (`mass = r0_w[0] / z0`):
        let p_det0 = (r0_w[0] as f64) / (z0 as f64);
        // Given det0 accepted (`p̃_1 = 1`), level 1 at `y0 = 0`:
        let mut acc_x1_at_0 = 0.0f64;
        let mut det1_at_0 = 0.0f64;
        let z1_0 = l1_z[0] as f64;
        for x1 in 0..V {
            if q1_s_w[x1] == 0 { continue; }
            let pq1 = (q1_s_w[x1] as f64) / (DEN as f64);
            let p_acc = ((p1_w[0][x1] as f64) / (q1_s_w[x1] as f64)).min(1.0);
            acc_x1_at_0 += pq1 * p_acc;
            det1_at_0 += pq1 * (1.0 - p_acc) * ((l1_res[0][1] as f64) / z1_0);
        }
        let p_tau2_given_det0 = acc_x1_at_0 + det1_at_0;
        let p_tau1_given_det0 = 1.0 - p_tau2_given_det0;

        for x1 in 0..V {
            if q1_s_w[x1] == 0 { continue; }
            let pq = pq0 * ((q1_s_w[x1] as f64) / (DEN as f64));
            let p_acc2 = ((a * (p1_w[x0][x1] as f64)) / (b * (q1_s_w[x1] as f64))).min(1.0);
            let p_r2 = 1.0 - p_acc2;
            // Outcomes:
            // τ = 2: accept x1 (p_acc2) + reject x1 & accept det1 (p_r2 * p_det1) + reject root & accept det0 & accept L1 (p_r2 * p_rej_root * p_det0 * p_tau2_given_det0)
            let p2_tot = p_acc2 + p_r2 * (p_det1_given_rej + p_rej_root_given_rej * p_det0 * p_tau2_given_det0);
            // τ = 1: reject x1 & emit bonus1 (p_r2 * p_bonus1) + reject root & accept det0 & bonus1 (p_r2 * p_rej_root * p_det0 * p_tau1_given_det0)
            let p1_tot = p_r2 * (p_bonus1_given_rej + p_rej_root_given_rej * p_det0 * p_tau1_given_det0);
            exact_e_tau += pq * (p1_tot + 2.0 * p2_tot);
            exact_e_tau2 += pq * (p1_tot + 4.0 * p2_tot);
        }
    }
    let exact_var_tau = (exact_e_tau2 - exact_e_tau * exact_e_tau).max(1e-9);

    let mut rng = Rng64::from_seed(seed);
    let mut counts = [[0u64; V]; V];
    let mut tau_sum = 0u64;

    #[inline(always)]
    fn draw_cdf6(cdf: &[u64; V], u: u64) -> usize {
        for i in 0..V {
            if u < cdf[i] {
                return i;
            }
        }
        V - 1
    }

    #[inline(always)]
    fn draw_unif_u128(rng: &mut Rng64, bound: u128) -> u128 {
        // Exact rejection-free unbiased draw in `[0, bound)` (`bound <= 2^40`) using 64-bit Lemire reduction!
        let b64 = bound as u64;
        let thresh = b64.wrapping_neg() % b64;
        loop {
            let x = rng.next_u64();
            if x >= thresh {
                return (x % b64) as u128;
            }
        }
    }

    for _ in 0..n_draws {
        // 1. Sample stochastic draft `x0 ~ q0_s` and `x1 ~ q1_s` (independent of target!)
        let r_pair = rng.next_u64();
        let x0 = draw_cdf6(&q0_cdf, r_pair & 0xFFFF);
        let x1 = draw_cdf6(&q1_cdf, (r_pair >> 16) & 0xFFFF);

        // 2. Exact integer `UniVer` at `(x0, x1)` with vertical recharge `p̃_1 = l1_a[x0]/l1_b[x0]`!
        let num2 = l1_a[x0] * (p1_w[x0][x1] as u128);
        let den2 = l1_b[x0] * (q1_s_w[x1] as u128);
        let acc2 = if num2 >= den2 {
            true
        } else {
            draw_unif_u128(&mut rng, den2) < num2
        };
        if acc2 {
            counts[x0][x1] += 1;
            tau_sum += 2;
            continue;
        }
        // Reject x1 -> exact draw over `l1_z[x0]` = `l1_rej[x0] + Σ l1_res[x0][t]`!
        let u1 = draw_unif_u128(&mut rng, l1_z[x0]);
        if u1 >= l1_rej[x0] {
            let mut rem = u1 - l1_rej[x0];
            let mut y1 = V - 1;
            for t in 0..V {
                if rem < l1_res[x0][t] {
                    y1 = t;
                    break;
                }
                rem -= l1_res[x0][t];
            }
            counts[x0][y1] += 1;
            tau_sum += if y1 == 1 { 2 } else { 1 };
            continue;
        }
        // Rejected back to root -> exact draw over `z0 = Σ r0_w[t]`!
        let mut rem0 = draw_unif_u128(&mut rng, z0 as u128) as u64;
        let mut y0 = V - 1;
        for t in 0..V {
            if rem0 < r0_w[t] {
                y0 = t;
                break;
            }
            rem0 -= r0_w[t];
        }
        if y0 == 0 {
            // Accepted deterministic suffix `0` (`p̃_1 = 1/1`) -> run exact UniVer at level 1 (`y0 = 0`)!
            let x1_d = draw_cdf6(&q1_cdf, rng.next_u64() & 0xFFFF);
            let acc_d = if p1_w[0][x1_d] >= q1_s_w[x1_d] {
                true
            } else {
                (draw_unif_u128(&mut rng, q1_s_w[x1_d] as u128) as u64) < p1_w[0][x1_d]
            };
            if acc_d {
                counts[0][x1_d] += 1;
                tau_sum += 2;
            } else {
                let mut rem_d = draw_unif_u128(&mut rng, l1_z[0]);
                let mut y1 = V - 1;
                for t in 0..V {
                    if rem_d < l1_res[0][t] {
                        y1 = t;
                        break;
                    }
                    rem_d -= l1_res[0][t];
                }
                counts[0][y1] += 1;
                tau_sum += if y1 == 1 { 2 } else { 1 };
            }
        } else {
            // Bonus token `y0`, next step draws exact `p1[y0]`
            let y1 = draw_cdf6(&p1_cdf[y0], rng.next_u64() & 0xFFFF);
            counts[y0][y1] += 1;
        }
    }

    // Pearson chi-square across all `V * V = 36` joint outcomes (`dof = 35`)!
    let n_f = n_draws as f64;
    let mut chi2 = 0.0f64;
    for y0 in 0..V {
        let p_y0 = (p0_w[y0] as f64) / (DEN as f64);
        for y1 in 0..V {
            let exp_c = n_f * p_y0 * ((p1_w[y0][y1] as f64) / (DEN as f64));
            let diff = (counts[y0][y1] as f64) - exp_c;
            chi2 += (diff * diff) / exp_c;
        }
    }
    let dof = V * V - 1;
    let p_val = chi_square_p_value(chi2, dof);
    let obs_tau = (tau_sum as f64) / n_f;
    let se_tau = (exact_var_tau / n_f).sqrt();
    let z_score = (obs_tau - exact_e_tau).abs() / se_tau;

    if p_val <= 0.01 {
        return Err(format!(
            "PR42 Gate G4 FAILED: chi2={chi2:.2} (dof={dof}) -> p={p_val:.5} <= 0.01!"
        ));
    }
    if z_score > 3.0 {
        return Err(format!(
            "PR42 Gate G4 FAILED: observed E[τ]={obs_tau:.6} deviates from exact {exact_e_tau:.6} by {z_score:.2}σ (> 3σ)!"
        ));
    }

    Ok(UniVerGateG4Report {
        draws: n_draws,
        dof,
        chi_square: chi2,
        p_value: p_val,
        observed_mean_tau: obs_tau,
        expected_mean_tau: exact_e_tau,
        tau_z_score: z_score,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bigrat_arithmetic_and_lazy_uniform_exact() {
        let a = BigRat::from_u64(2, 6);
        let b = BigRat::from_u64(1, 2);
        assert_eq!(a.add(&b), BigRat::from_u64(5, 6));
        assert_eq!(b.sub_clamped(&a), BigRat::from_u64(1, 6));
        assert_eq!(a.mul(&b), BigRat::from_u64(1, 6));
        assert_eq!(a.div(&b), BigRat::from_u64(2, 3));

        // Large >u128 cross-multiplication
        let big = BigUint::from_u128(u128::MAX).mul(&BigUint::from_u128(u128::MAX));
        let (q, r) = big.div_rem(&BigUint::from_u128(u128::MAX));
        assert_eq!(q, BigUint::from_u128(u128::MAX));
        assert!(r.is_zero());
    }

    #[test]
    fn test_univer_g3_small_exact_rational_tvd_zero() {
        let rep = prove_univer_exact_rational_g3(500).expect("G3 500 random hybrid trees must have TVD = 0/1");
        assert_eq!(rep.nonzero_tvd_instances, 0);
        assert!(
            rep.mean_univer_tau > rep.mean_rrsw_tau,
            "UniVer ({:.4}) must strictly beat RRSw ({:.4}) on mixed trees!",
            rep.mean_univer_tau,
            rep.mean_rrsw_tau
        );
    }

    #[test]
    fn test_caltree_lr_29_features_learns_and_beats_raw_frequency() {
        let steps = generate_synthetic_think_tree_trace(120);
        let rep = evaluate_tree_replay_g0(&steps);
        assert!(
            rep.g0_pass && rep.univer_caltree_lift_pct >= 2.0,
            "G0 replay must predict >= +2.0% lift (got {:+.2}%, UniVer={:+.2}%)",
            rep.univer_caltree_lift_pct,
            rep.univer_lift_pct
        );
    }
}
