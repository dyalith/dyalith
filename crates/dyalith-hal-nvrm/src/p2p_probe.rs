//! Bidirectional posted-write P2P boot probe (`A -> B` AND `B -> A`) with deterministic
//! canary verification, latency/bandwidth measurement, and automatic host-bounce fallback.
//!
//! Hardware reality: driver capability flags (`cudaDeviceCanAccessPeer`, RM `P2pCapsInfo`,
//! or even `UVM_MAP_EXTERNAL_ALLOCATION` success) can silently lie on broken PCIe ACS
//! topologies, asymmetric riser slots, or BIOS configurations that redirect peer-to-peer
//! TLPs upstream or drop posted writes silently. This module refuses to trust capability
//! flags alone: every directed edge `(src -> dst)` is actively tested with a unique
//! pre-poisoned posted-write canary pattern, read back from `dst`'s memory view, timed,
//! and verified before enabling direct BAR1 P2P. Any asymmetric or degraded pair falls
//! back cleanly in BOTH directions to pinned host-RAM bounce (`NV1_MEMORY_SYSTEM`).
//!
//! ## Attribution & Primary Sources
//!
//! ### (a) Primary Scientific / Specification Origins
//! - PCI-SIG, *PCI Express Base Specification* (Rev. 2.0–6.0), Section 2.4 (Transaction
//!   Ordering — Posted Requests vs. Non-Posted Requests / Completions) and Section 6.12
//!   (Access Control Services, ACS: Source Validation, P2P Request Redirect, P2P
//!   Completion Redirect, Upstream Forwarding, and Direct Translated P2P).
//! - Steele, Lea, & Flood (2014), *"Fast Splittable Pseudorandom Number Generators"*,
//!   ACM OOPSLA 2014 (SplitMix64 mixing function used for deterministic per-edge/per-nonce
//!   canary generation).
//!
//! ### (b) Modern Open-Source Engineering Inspiration / Adaptation
//! - Alexey Fateev (`@superalesha`), *Tundra* — engineering adaptation of a bidirectional
//!   boot-time posted-write P2P canary probe verifying both directions (`A -> B` and
//!   `B -> A`) with automatic fallback to pinned host-RAM relay. (Engineering adaptation,
//!   not the origin of PCIe ordering or ACS semantics.)
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use crate::volta_dev::P2pCapsInfo;

/// Default posted-write canary payload per directed probe (`64 KiB`, multiple of 8 bytes).
pub const DEFAULT_P2P_CANARY_BYTES: usize = 64 * 1024;
/// Default measured iterations per direction after warmup.
pub const DEFAULT_P2P_PROBE_ITERS: usize = 4;
/// Default warmup iterations per direction before timing.
pub const DEFAULT_P2P_WARMUP_ITERS: usize = 1;
/// Domain-separated magic constant referencing `NV50_P2P (0x503B)`.
pub const P2P_CANARY_MAGIC: u64 = 0xD1A1_17F0_2027_503B;
/// Distinct poison-pattern domain separator written to `dst` prior to each posted write.
const P2P_POISON_DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;

/// Selected inter-GPU transfer transport after bidirectional boot verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P2pTransportKind {
    /// Trivial self-edge (`a == b`).
    SelfLoop,
    /// Verified healthy in BOTH `a -> b` and `b -> a` via posted-write canary.
    DirectBar1P2p,
    /// Safe fallback via page-locked host RAM (`NV1_MEMORY_SYSTEM`).
    PinnedHostBounce,
}

/// Reason a directed edge or pair failed P2P verification.
#[derive(Debug, Clone, PartialEq)]
pub enum P2pFailureReason {
    /// Driver capability query returned unsupported for this direction.
    DriverReportsUnsupported,
    /// Cross-NUMA (`SYS` / UPI) link rejected by policy (`require_same_numa = true`).
    SameNuMaRequired,
    /// Destination buffer poisoning failed prior to posted write.
    PoisonError { detail: String },
    /// Posted write (`src -> dst`) returned a transport error.
    WriteError { detail: String },
    /// Readback from destination memory view failed.
    ReadbackError { detail: String },
    /// Destination still held the pre-write poison pattern (silent ACS drop or stale visibility).
    StaleVisibility { word_index: usize },
    /// Destination contained neither the canary nor the poison pattern (corruption / partial write).
    CanaryMismatch {
        word_index: usize,
        expected: u64,
        observed: u64,
    },
    /// Canary matched, but effective bandwidth fell below configured floor.
    BelowMinBandwidth { measured_gb_s: f64, min_gb_s: f64 },
    /// One direction succeeded while the reverse direction failed (asymmetric ACS / riser fault).
    AsymmetricPeerFailure {
        working_dir: (usize, usize),
        failed_dir: (usize, usize),
    },
}

/// Configuration for [`P2pMatrixProbe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct P2pProbeConfig {
    /// Posted-write payload size in bytes (`>= 8`, multiple of 8).
    pub payload_bytes: usize,
    /// Number of measured iterations per direction (`>= 1`).
    pub iterations: usize,
    /// Number of unmeasured warmup iterations per direction before timing.
    pub warmup_iters: usize,
    /// Optional minimum effective decimal GB/s required per direction (`0.0` disables floor).
    pub min_bandwidth_gb_s: f64,
    /// Reject cross-NUMA (`!same_numa`) pairs without issuing posted writes (Dyalith UPI safety rule).
    pub require_same_numa: bool,
}

impl Default for P2pProbeConfig {
    fn default() -> Self {
        Self {
            payload_bytes: DEFAULT_P2P_CANARY_BYTES,
            iterations: DEFAULT_P2P_PROBE_ITERS,
            warmup_iters: DEFAULT_P2P_WARMUP_ITERS,
            min_bandwidth_gb_s: 0.0,
            require_same_numa: true,
        }
    }
}

impl P2pProbeConfig {
    /// Validate probe parameters before issuing any transport calls.
    pub fn validate(&self) -> Result<(), String> {
        if self.payload_bytes < 8 || self.payload_bytes % 8 != 0 {
            return Err(format!(
                "p2p probe payload_bytes must be >= 8 and divisible by 8 (got {})",
                self.payload_bytes
            ));
        }
        if self.iterations == 0 {
            return Err("p2p probe iterations must be >= 1".to_string());
        }
        if !self.min_bandwidth_gb_s.is_finite() || self.min_bandwidth_gb_s < 0.0 {
            return Err(format!(
                "p2p probe min_bandwidth_gb_s must be finite and >= 0.0 (got {})",
                self.min_bandwidth_gb_s
            ));
        }
        Ok(())
    }
}

/// Directed probe result for a single ordered edge `(src_gpu -> dst_gpu)`.
#[derive(Debug, Clone, PartialEq)]
pub struct P2pDirProbeResult {
    pub src_gpu: usize,
    pub dst_gpu: usize,
    pub same_numa: bool,
    pub driver_flag_ok: bool,
    pub write_ok: bool,
    pub canary_ok: bool,
    pub stale_poison_detected: bool,
    pub latency_us: f64,
    pub bandwidth_gb_s: f64,
    pub payload_bytes: usize,
    pub iterations: usize,
    pub failure: Option<P2pFailureReason>,
}

impl P2pDirProbeResult {
    /// True iff this directed edge passed capability, posted-write, canary, and bandwidth checks.
    #[inline]
    pub fn passed(&self) -> bool {
        self.driver_flag_ok && self.write_ok && self.canary_ok && self.failure.is_none()
    }
}

/// Symmetric bidirectional link health verdict for an unordered GPU pair `(a, b)`.
#[derive(Debug, Clone, PartialEq)]
pub enum P2pLinkHealth {
    /// Diagonal self-edge (`a == b`).
    SelfLink,
    /// Both `a -> b` and `b -> a` verified via posted-write canary round-trip.
    HealthyBidirectional {
        fwd_latency_us: f64,
        rev_latency_us: f64,
        fwd_bw_gb_s: f64,
        rev_bw_gb_s: f64,
    },
    /// Exactly one direction passed while the opposite direction failed.
    AsymmetricFailure {
        fwd: P2pDirProbeResult,
        rev: P2pDirProbeResult,
        recommended: P2pTransportKind,
    },
    /// Neither direction passed verification.
    Failed {
        reason: P2pFailureReason,
        recommended: P2pTransportKind,
    },
}

impl P2pLinkHealth {
    #[inline]
    pub fn is_healthy_bidirectional(&self) -> bool {
        matches!(self, Self::HealthyBidirectional { .. })
    }

    #[inline]
    pub fn transport(&self) -> P2pTransportKind {
        match self {
            Self::SelfLink => P2pTransportKind::SelfLoop,
            Self::HealthyBidirectional { .. } => P2pTransportKind::DirectBar1P2p,
            Self::AsymmetricFailure { recommended, .. } | Self::Failed { recommended, .. } => {
                *recommended
            }
        }
    }

    #[inline]
    pub fn min_bandwidth_gb_s(&self) -> f64 {
        match self {
            Self::HealthyBidirectional {
                fwd_bw_gb_s,
                rev_bw_gb_s,
                ..
            } => fwd_bw_gb_s.min(*rev_bw_gb_s),
            _ => 0.0,
        }
    }

    #[inline]
    pub fn max_latency_us(&self) -> f64 {
        match self {
            Self::HealthyBidirectional {
                fwd_latency_us,
                rev_latency_us,
                ..
            } => fwd_latency_us.max(*rev_latency_us),
            _ => f64::INFINITY,
        }
    }
}

/// Complete `N x N` directed and bidirectional P2P boot-probe matrix report.
#[derive(Debug, Clone, PartialEq)]
pub struct P2pMatrixReport {
    pub gpu_count: usize,
    /// Row-major `gpu_count * gpu_count` directed edge results (`src * N + dst`).
    pub directed: Vec<P2pDirProbeResult>,
    /// Row-major symmetric pair health (`a * N + b`).
    pub pair_health: Vec<P2pLinkHealth>,
    /// Row-major symmetric transport choice (`a * N + b`).
    pub pair_transport: Vec<P2pTransportKind>,
    /// True iff every off-diagonal pair is `HealthyBidirectional`.
    pub all_bidirectional_ok: bool,
    /// Canonical `(a, b)` pairs with `a < b` forced to `PinnedHostBounce`.
    pub fallback_pairs: Vec<(usize, usize)>,
}

impl P2pMatrixReport {
    pub fn directed(&self, src: usize, dst: usize) -> Option<&P2pDirProbeResult> {
        if src >= self.gpu_count || dst >= self.gpu_count {
            return None;
        }
        Some(&self.directed[src * self.gpu_count + dst])
    }

    pub fn link_health(&self, a: usize, b: usize) -> Option<&P2pLinkHealth> {
        if a >= self.gpu_count || b >= self.gpu_count {
            return None;
        }
        Some(&self.pair_health[a * self.gpu_count + b])
    }

    pub fn transport_for(&self, a: usize, b: usize) -> P2pTransportKind {
        if a >= self.gpu_count || b >= self.gpu_count {
            return P2pTransportKind::PinnedHostBounce;
        }
        self.pair_transport[a * self.gpu_count + b]
    }

    /// True iff every consecutive edge in a ring `r[0] -> r[1] -> ... -> r[k-1] -> r[0]`
    /// passed bidirectional BAR1 P2P verification.
    pub fn can_use_p2p_ring(&self, ring: &[usize]) -> bool {
        if ring.len() <= 1 {
            return true;
        }
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            if self.transport_for(a, b) != P2pTransportKind::DirectBar1P2p {
                return false;
            }
        }
        true
    }

    /// One-line human-readable boot log summary.
    pub fn summary_line(&self) -> String {
        let total_pairs = self.gpu_count.saturating_mul(self.gpu_count.saturating_sub(1)) / 2;
        let ok_pairs = total_pairs.saturating_sub(self.fallback_pairs.len());
        format!(
            "p2p-probe: {} GPUs, {ok_pairs}/{total_pairs} bidirectional pairs healthy, {} host-bounce fallbacks",
            self.gpu_count,
            self.fallback_pairs.len()
        )
    }
}

/// Hardware-abstracted transport enabling live RM/BAR1 probing and deterministic offline testing.
pub trait P2pProbeTransport {
    /// Total number of GPUs participating in the probe matrix.
    fn gpu_count(&self) -> usize;

    /// Driver-reported capability flag (e.g., `cudaDeviceCanAccessPeer` / RM `P2pCapsInfo`).
    /// Note: this flag is NOT trusted on its own — it may falsely report `true` under ACS faults.
    fn driver_reports_p2p(&self, src: usize, dst: usize) -> bool;

    /// Whether `src` and `dst` reside on the same CPU socket / NUMA node.
    fn same_numa(&self, src: usize, dst: usize) -> bool;

    /// Pre-fill `dst`'s probe slot (reserved for traffic from `src`) with `poison` bytes
    /// and flush visibility so a dropped posted write leaves detectable stale bytes.
    fn prepare_dst_poison(&mut self, dst: usize, src: usize, poison: &[u8]) -> Result<(), String>;

    /// Issue a posted write of `payload` from `src` to `dst`, execute required memory fence
    /// (`SYS_MEMBAR` / completion poll), and return measured elapsed nanoseconds.
    fn posted_write(&mut self, src: usize, dst: usize, payload: &[u8]) -> Result<u64, String>;

    /// Read back `dst`'s probe slot (from `dst`'s own memory view) into `out`.
    fn read_back_dst(&mut self, dst: usize, src: usize, out: &mut [u8]) -> Result<(), String>;
}

/// Helper converting a pair of RM [`P2pCapsInfo`] queries into directed `(a->b, b->a)` flags.
#[inline]
pub fn caps_pair_flags(caps_ab: &P2pCapsInfo, caps_ba: &P2pCapsInfo) -> (bool, bool) {
    let ab = caps_ab.writes_supported && caps_ab.reads_supported && caps_ab.pci_bar1_supported;
    let ba = caps_ba.writes_supported && caps_ba.reads_supported && caps_ba.pci_bar1_supported;
    (ab, ba)
}

/// SplitMix64 finalizer (Steele, Lea, & Flood, 2014) for deterministic canary generation.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic canary word unique to `(src, dst, nonce, word_idx)`.
#[inline]
pub fn canary_word(src: usize, dst: usize, nonce: u64, word_idx: usize) -> u64 {
    let seed = P2P_CANARY_MAGIC
        ^ ((src as u64).rotate_left(17))
        ^ ((dst as u64).rotate_left(33))
        ^ nonce.wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ (word_idx as u64);
    splitmix64(seed)
}

/// Deterministic pre-write poison word guaranteed distinct from [`canary_word`].
#[inline]
pub fn poison_word(src: usize, dst: usize, nonce: u64, word_idx: usize) -> u64 {
    canary_word(src, dst, nonce, word_idx) ^ P2P_POISON_DOMAIN
}

/// Fill `buf` with the deterministic little-endian canary sequence for `(src, dst, nonce)`.
pub fn fill_canary_pattern(buf: &mut [u8], src: usize, dst: usize, nonce: u64) {
    let rem_idx = buf.len() / 8;
    let mut chunks = buf.chunks_exact_mut(8);
    for (idx, chunk) in chunks.by_ref().enumerate() {
        chunk.copy_from_slice(&canary_word(src, dst, nonce, idx).to_le_bytes());
    }
    let rem = chunks.into_remainder();
    if !rem.is_empty() {
        let w = canary_word(src, dst, nonce, rem_idx).to_le_bytes();
        rem.copy_from_slice(&w[..rem.len()]);
    }
}

/// Fill `buf` with the deterministic pre-write poison pattern for `(src, dst, nonce)`.
pub fn fill_poison_pattern(buf: &mut [u8], src: usize, dst: usize, nonce: u64) {
    let rem_idx = buf.len() / 8;
    let mut chunks = buf.chunks_exact_mut(8);
    for (idx, chunk) in chunks.by_ref().enumerate() {
        chunk.copy_from_slice(&poison_word(src, dst, nonce, idx).to_le_bytes());
    }
    let rem = chunks.into_remainder();
    if !rem.is_empty() {
        let w = poison_word(src, dst, nonce, rem_idx).to_le_bytes();
        rem.copy_from_slice(&w[..rem.len()]);
    }
}

/// Verify `observed` matches the exact canary sequence for `(src, dst, nonce)`.
///
/// Distinguishes [`P2pFailureReason::StaleVisibility`] (poison bytes remained unchanged —
/// classic silent ACS drop or missing barrier) from [`P2pFailureReason::CanaryMismatch`].
pub fn verify_canary_pattern(
    observed: &[u8],
    src: usize,
    dst: usize,
    nonce: u64,
) -> Result<(), P2pFailureReason> {
    let mut chunks = observed.chunks_exact(8);
    for (idx, chunk) in chunks.by_ref().enumerate() {
        let got = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let exp = canary_word(src, dst, nonce, idx);
        if got != exp {
            if got == poison_word(src, dst, nonce, idx) {
                return Err(P2pFailureReason::StaleVisibility { word_index: idx });
            }
            return Err(P2pFailureReason::CanaryMismatch {
                word_index: idx,
                expected: exp,
                observed: got,
            });
        }
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let idx = observed.len() / 8;
        let exp_bytes = canary_word(src, dst, nonce, idx).to_le_bytes();
        let poison_bytes = poison_word(src, dst, nonce, idx).to_le_bytes();
        if rem == &poison_bytes[..rem.len()] {
            return Err(P2pFailureReason::StaleVisibility { word_index: idx });
        }
        if rem != &exp_bytes[..rem.len()] {
            let mut exp_pad = [0u8; 8];
            let mut got_pad = [0u8; 8];
            exp_pad[..rem.len()].copy_from_slice(&exp_bytes[..rem.len()]);
            got_pad[..rem.len()].copy_from_slice(rem);
            return Err(P2pFailureReason::CanaryMismatch {
                word_index: idx,
                expected: u64::from_le_bytes(exp_pad),
                observed: u64::from_le_bytes(got_pad),
            });
        }
    }
    Ok(())
}

/// Compute decimal GB/s from `payload_bytes` and `elapsed_ns` without returning `inf`/`NaN`.
#[inline]
fn effective_gb_s(payload_bytes: usize, elapsed_ns: u64) -> f64 {
    if elapsed_ns == 0 {
        return 0.0;
    }
    // 1 byte / 1 ns == 1e9 bytes / s == 1 decimal GB/s.
    payload_bytes as f64 / elapsed_ns as f64
}

#[inline]
fn median_u64(samples: &mut [u64]) -> u64 {
    samples.sort_unstable();
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        samples[mid - 1].saturating_add(samples[mid]) / 2
    }
}

/// Bidirectional posted-write P2P matrix verifier.
#[derive(Debug, Clone, Copy)]
pub struct P2pMatrixProbe {
    config: P2pProbeConfig,
}

impl Default for P2pMatrixProbe {
    fn default() -> Self {
        Self::default_probe()
    }
}

impl P2pMatrixProbe {
    pub fn new(config: P2pProbeConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn default_probe() -> Self {
        Self {
            config: P2pProbeConfig::default(),
        }
    }

    #[inline]
    pub fn config(&self) -> P2pProbeConfig {
        self.config
    }

    fn probe_direction<T: P2pProbeTransport>(
        &self,
        transport: &mut T,
        src: usize,
        dst: usize,
        poison_buf: &mut [u8],
        payload_buf: &mut [u8],
        readback_buf: &mut [u8],
    ) -> P2pDirProbeResult {
        if src == dst {
            return P2pDirProbeResult {
                src_gpu: src,
                dst_gpu: dst,
                same_numa: true,
                driver_flag_ok: true,
                write_ok: true,
                canary_ok: true,
                stale_poison_detected: false,
                latency_us: 0.0,
                bandwidth_gb_s: 0.0,
                payload_bytes: 0,
                iterations: 0,
                failure: None,
            };
        }

        let same_numa = transport.same_numa(src, dst);
        let driver_flag_ok = transport.driver_reports_p2p(src, dst);

        if self.config.require_same_numa && !same_numa {
            return P2pDirProbeResult {
                src_gpu: src,
                dst_gpu: dst,
                same_numa,
                driver_flag_ok,
                write_ok: false,
                canary_ok: false,
                stale_poison_detected: false,
                latency_us: 0.0,
                bandwidth_gb_s: 0.0,
                payload_bytes: self.config.payload_bytes,
                iterations: 0,
                failure: Some(P2pFailureReason::SameNuMaRequired),
            };
        }

        if !driver_flag_ok {
            return P2pDirProbeResult {
                src_gpu: src,
                dst_gpu: dst,
                same_numa,
                driver_flag_ok,
                write_ok: false,
                canary_ok: false,
                stale_poison_detected: false,
                latency_us: 0.0,
                bandwidth_gb_s: 0.0,
                payload_bytes: self.config.payload_bytes,
                iterations: 0,
                failure: Some(P2pFailureReason::DriverReportsUnsupported),
            };
        }

        let total_rounds = self.config.warmup_iters.saturating_add(self.config.iterations);
        let mut samples_ns = Vec::with_capacity(self.config.iterations);
        let mut write_ok = false;

        for round in 0..total_rounds {
            // Rotate nonce every round so stale data from an earlier round can never falsely pass.
            let nonce = (round as u64).wrapping_add(1);
            fill_poison_pattern(poison_buf, src, dst, nonce);
            fill_canary_pattern(payload_buf, src, dst, nonce);
            readback_buf.fill(0);

            if let Err(detail) = transport.prepare_dst_poison(dst, src, poison_buf) {
                return P2pDirProbeResult {
                    src_gpu: src,
                    dst_gpu: dst,
                    same_numa,
                    driver_flag_ok,
                    write_ok,
                    canary_ok: false,
                    stale_poison_detected: false,
                    latency_us: 0.0,
                    bandwidth_gb_s: 0.0,
                    payload_bytes: self.config.payload_bytes,
                    iterations: samples_ns.len(),
                    failure: Some(P2pFailureReason::PoisonError { detail }),
                };
            }

            let elapsed_ns = match transport.posted_write(src, dst, payload_buf) {
                Ok(ns) => {
                    write_ok = true;
                    ns
                }
                Err(detail) => {
                    return P2pDirProbeResult {
                        src_gpu: src,
                        dst_gpu: dst,
                        same_numa,
                        driver_flag_ok,
                        write_ok: false,
                        canary_ok: false,
                        stale_poison_detected: false,
                        latency_us: 0.0,
                        bandwidth_gb_s: 0.0,
                        payload_bytes: self.config.payload_bytes,
                        iterations: samples_ns.len(),
                        failure: Some(P2pFailureReason::WriteError { detail }),
                    };
                }
            };

            if let Err(detail) = transport.read_back_dst(dst, src, readback_buf) {
                return P2pDirProbeResult {
                    src_gpu: src,
                    dst_gpu: dst,
                    same_numa,
                    driver_flag_ok,
                    write_ok: true,
                    canary_ok: false,
                    stale_poison_detected: false,
                    latency_us: 0.0,
                    bandwidth_gb_s: 0.0,
                    payload_bytes: self.config.payload_bytes,
                    iterations: samples_ns.len(),
                    failure: Some(P2pFailureReason::ReadbackError { detail }),
                };
            }

            if let Err(reason) = verify_canary_pattern(readback_buf, src, dst, nonce) {
                let stale = matches!(reason, P2pFailureReason::StaleVisibility { .. });
                return P2pDirProbeResult {
                    src_gpu: src,
                    dst_gpu: dst,
                    same_numa,
                    driver_flag_ok,
                    write_ok: true,
                    canary_ok: false,
                    stale_poison_detected: stale,
                    latency_us: 0.0,
                    bandwidth_gb_s: 0.0,
                    payload_bytes: self.config.payload_bytes,
                    iterations: samples_ns.len(),
                    failure: Some(reason),
                };
            }

            if round >= self.config.warmup_iters {
                samples_ns.push(elapsed_ns);
            }
        }

        let med_ns = median_u64(&mut samples_ns);
        let latency_us = med_ns as f64 / 1000.0;
        let bandwidth_gb_s = effective_gb_s(self.config.payload_bytes, med_ns);

        let failure = if self.config.min_bandwidth_gb_s > 0.0
            && bandwidth_gb_s < self.config.min_bandwidth_gb_s
        {
            Some(P2pFailureReason::BelowMinBandwidth {
                measured_gb_s: bandwidth_gb_s,
                min_gb_s: self.config.min_bandwidth_gb_s,
            })
        } else {
            None
        };

        P2pDirProbeResult {
            src_gpu: src,
            dst_gpu: dst,
            same_numa,
            driver_flag_ok,
            write_ok,
            canary_ok: true,
            stale_poison_detected: false,
            latency_us,
            bandwidth_gb_s,
            payload_bytes: self.config.payload_bytes,
            iterations: samples_ns.len(),
            failure,
        }
    }

    /// Execute the full `N x N` directed probe and evaluate bidirectional health per pair.
    pub fn probe_matrix<T: P2pProbeTransport>(
        &self,
        transport: &mut T,
    ) -> Result<P2pMatrixReport, String> {
        let n = transport.gpu_count();
        if n == 0 {
            return Err("p2p probe requires at least 1 GPU".to_string());
        }

        let mut poison_buf = vec![0u8; self.config.payload_bytes];
        let mut payload_buf = vec![0u8; self.config.payload_bytes];
        let mut readback_buf = vec![0u8; self.config.payload_bytes];

        let mut directed = Vec::with_capacity(n * n);
        for src in 0..n {
            for dst in 0..n {
                directed.push(self.probe_direction(
                    transport,
                    src,
                    dst,
                    &mut poison_buf,
                    &mut payload_buf,
                    &mut readback_buf,
                ));
            }
        }

        let mut pair_health = vec![P2pLinkHealth::SelfLink; n * n];
        let mut pair_transport = vec![P2pTransportKind::SelfLoop; n * n];
        let mut fallback_pairs = Vec::new();

        for a in 0..n {
            for b in (a + 1)..n {
                let fwd = directed[a * n + b].clone();
                let rev = directed[b * n + a].clone();
                let (health, tx) = match (fwd.passed(), rev.passed()) {
                    (true, true) => (
                        P2pLinkHealth::HealthyBidirectional {
                            fwd_latency_us: fwd.latency_us,
                            rev_latency_us: rev.latency_us,
                            fwd_bw_gb_s: fwd.bandwidth_gb_s,
                            rev_bw_gb_s: rev.bandwidth_gb_s,
                        },
                        P2pTransportKind::DirectBar1P2p,
                    ),
                    (true, false) | (false, true) => (
                        P2pLinkHealth::AsymmetricFailure {
                            fwd,
                            rev,
                            recommended: P2pTransportKind::PinnedHostBounce,
                        },
                        P2pTransportKind::PinnedHostBounce,
                    ),
                    (false, false) => {
                        let reason = fwd
                            .failure
                            .clone()
                            .or_else(|| rev.failure.clone())
                            .unwrap_or(P2pFailureReason::DriverReportsUnsupported);
                        (
                            P2pLinkHealth::Failed {
                                reason,
                                recommended: P2pTransportKind::PinnedHostBounce,
                            },
                            P2pTransportKind::PinnedHostBounce,
                        )
                    }
                };
                if tx == P2pTransportKind::PinnedHostBounce {
                    fallback_pairs.push((a, b));
                }
                pair_health[a * n + b] = health.clone();
                pair_health[b * n + a] = health;
                pair_transport[a * n + b] = tx;
                pair_transport[b * n + a] = tx;
            }
        }

        let all_bidirectional_ok = fallback_pairs.is_empty();
        Ok(P2pMatrixReport {
            gpu_count: n,
            directed,
            pair_health,
            pair_transport,
            all_bidirectional_ok,
            fallback_pairs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    enum EdgeFault {
        None,
        /// Silently drops posted write, leaving poison bytes in destination.
        SilentAcsDrop,
        /// Flips one bit at the given byte offset during transit.
        CorruptByte(usize),
        /// Ignores the new write and replays the previous successful round's bytes.
        ReplayStaleRound,
        /// Returns an explicit transport error on write.
        WriteErr,
    }

    struct MockP2pTransport {
        n: usize,
        numa_of: Vec<usize>,
        driver_ok: Vec<bool>,
        latency_ns: Vec<u64>,
        faults: Vec<EdgeFault>,
        slots: Vec<Vec<u8>>,
        last_good: Vec<Option<Vec<u8>>>,
    }

    impl MockP2pTransport {
        fn new(n: usize, numa_of: Vec<usize>, payload_bytes: usize) -> Self {
            Self {
                n,
                numa_of,
                driver_ok: vec![true; n * n],
                latency_ns: vec![5_000; n * n], // 5.0 us => 13.1072 GB/s at 64 KiB
                faults: vec![EdgeFault::None; n * n],
                slots: vec![vec![0u8; payload_bytes]; n * n],
                last_good: vec![None; n * n],
            }
        }

        fn idx(&self, src: usize, dst: usize) -> usize {
            src * self.n + dst
        }
    }

    impl P2pProbeTransport for MockP2pTransport {
        fn gpu_count(&self) -> usize {
            self.n
        }

        fn driver_reports_p2p(&self, src: usize, dst: usize) -> bool {
            self.driver_ok[self.idx(src, dst)]
        }

        fn same_numa(&self, src: usize, dst: usize) -> bool {
            self.numa_of[src] == self.numa_of[dst]
        }

        fn prepare_dst_poison(
            &mut self,
            dst: usize,
            src: usize,
            poison: &[u8],
        ) -> Result<(), String> {
            let idx = self.idx(src, dst);
            self.slots[idx].copy_from_slice(poison);
            Ok(())
        }

        fn posted_write(&mut self, src: usize, dst: usize, payload: &[u8]) -> Result<u64, String> {
            let idx = self.idx(src, dst);
            match self.faults[idx] {
                EdgeFault::None => {
                    self.slots[idx].copy_from_slice(payload);
                    self.last_good[idx] = Some(payload.to_vec());
                    Ok(self.latency_ns[idx])
                }
                EdgeFault::SilentAcsDrop => Ok(self.latency_ns[idx]),
                EdgeFault::CorruptByte(off) => {
                    self.slots[idx].copy_from_slice(payload);
                    self.slots[idx][off] ^= 0x01;
                    Ok(self.latency_ns[idx])
                }
                EdgeFault::ReplayStaleRound => {
                    if let Some(prev) = &self.last_good[idx] {
                        self.slots[idx].copy_from_slice(prev);
                    }
                    // Prime round 0 so round 1 tests stale-replay detection.
                    if self.last_good[idx].is_none() {
                        self.slots[idx].copy_from_slice(payload);
                        self.last_good[idx] = Some(payload.to_vec());
                    }
                    Ok(self.latency_ns[idx])
                }
                EdgeFault::WriteErr => Err("mock BAR1 EIO".to_string()),
            }
        }

        fn read_back_dst(&mut self, dst: usize, src: usize, out: &mut [u8]) -> Result<(), String> {
            let idx = self.idx(src, dst);
            out.copy_from_slice(&self.slots[idx]);
            Ok(())
        }
    }

    #[test]
    fn healthy_4gpu_intra_numa_passes_and_rejects_cross_numa_upi() {
        let cfg = P2pProbeConfig::default();
        let mut mock = MockP2pTransport::new(4, vec![0, 0, 1, 1], cfg.payload_bytes);
        let probe = P2pMatrixProbe::new(cfg).unwrap();
        let report = probe.probe_matrix(&mut mock).unwrap();

        assert_eq!(report.gpu_count, 4);
        assert!(report.link_health(0, 1).unwrap().is_healthy_bidirectional());
        assert!(report.link_health(2, 3).unwrap().is_healthy_bidirectional());
        assert_eq!(report.transport_for(0, 1), P2pTransportKind::DirectBar1P2p);
        assert_eq!(report.transport_for(2, 3), P2pTransportKind::DirectBar1P2p);

        // Cross-socket pairs (0<->2, 0<->3, 1<->2, 1<->3) must fall back to PinnedHostBounce.
        for &(a, b) in &[(0, 2), (0, 3), (1, 2), (1, 3)] {
            assert_eq!(report.transport_for(a, b), P2pTransportKind::PinnedHostBounce);
            assert_eq!(report.transport_for(b, a), P2pTransportKind::PinnedHostBounce);
            assert!(matches!(
                report.link_health(a, b).unwrap(),
                P2pLinkHealth::Failed {
                    reason: P2pFailureReason::SameNuMaRequired,
                    recommended: P2pTransportKind::PinnedHostBounce,
                }
            ));
        }

        assert!(!report.all_bidirectional_ok);
        assert_eq!(report.fallback_pairs, vec![(0, 2), (0, 3), (1, 2), (1, 3)]);
        assert!(!report.can_use_p2p_ring(&[0, 1, 2, 3]));
        assert!(report.can_use_p2p_ring(&[0, 1]));
        assert!(report.can_use_p2p_ring(&[2, 3]));

        let h01 = report.link_health(0, 1).unwrap();
        assert!((h01.max_latency_us() - 5.0).abs() < 1e-9);
        assert!((h01.min_bandwidth_gb_s() - (65_536.0 / 5_000.0)).abs() < 1e-9);
        assert!(report.summary_line().contains("2/6 bidirectional pairs healthy"));
    }

    #[test]
    fn healthy_full_switch_passes_all_pairs_and_ring() {
        let cfg = P2pProbeConfig {
            payload_bytes: 64 * 1024,
            iterations: 3,
            warmup_iters: 1,
            min_bandwidth_gb_s: 8.0,
            require_same_numa: false,
        };
        let mut mock = MockP2pTransport::new(4, vec![0, 0, 1, 1], cfg.payload_bytes);
        let probe = P2pMatrixProbe::new(cfg).unwrap();
        let report = probe.probe_matrix(&mut mock).unwrap();

        assert!(report.all_bidirectional_ok);
        assert!(report.fallback_pairs.is_empty());
        assert!(report.can_use_p2p_ring(&[0, 1, 2, 3]));
    }

    #[test]
    fn catches_driver_lie_asymmetric_acs_silent_drop_and_falls_back_both_dirs() {
        let cfg = P2pProbeConfig::default();
        let mut mock = MockP2pTransport::new(4, vec![0, 0, 1, 1], cfg.payload_bytes);
        // Driver lies: reports P2P OK on 0<->1, but 1->0 silently drops posted writes due to ACS.
        let idx_10 = mock.idx(1, 0);
        mock.faults[idx_10] = EdgeFault::SilentAcsDrop;

        let report = P2pMatrixProbe::default_probe().probe_matrix(&mut mock).unwrap();
        let d01 = report.directed(0, 1).unwrap();
        let d10 = report.directed(1, 0).unwrap();
        assert!(d01.passed());
        assert!(!d10.passed());
        assert!(d10.driver_flag_ok);
        assert!(d10.stale_poison_detected);
        assert_eq!(
            d10.failure,
            Some(P2pFailureReason::StaleVisibility { word_index: 0 })
        );

        // Both directions (0,1) and (1,0) MUST fall back to PinnedHostBounce, while (2,3) stays P2P.
        assert_eq!(report.transport_for(0, 1), P2pTransportKind::PinnedHostBounce);
        assert_eq!(report.transport_for(1, 0), P2pTransportKind::PinnedHostBounce);
        assert!(matches!(
            report.link_health(0, 1).unwrap(),
            P2pLinkHealth::AsymmetricFailure {
                recommended: P2pTransportKind::PinnedHostBounce,
                ..
            }
        ));
        assert_eq!(report.transport_for(2, 3), P2pTransportKind::DirectBar1P2p);
    }

    #[test]
    fn catches_corrupted_canary_and_stale_replay_across_nonces() {
        let cfg = P2pProbeConfig {
            payload_bytes: 1024,
            iterations: 2,
            warmup_iters: 1,
            min_bandwidth_gb_s: 0.0,
            require_same_numa: true,
        };
        let mut mock = MockP2pTransport::new(2, vec![0, 0], cfg.payload_bytes);
        let idx_01 = mock.idx(0, 1);
        let idx_10 = mock.idx(1, 0);
        mock.faults[idx_01] = EdgeFault::CorruptByte(16); // word_index = 2
        mock.faults[idx_10] = EdgeFault::ReplayStaleRound;

        let report = P2pMatrixProbe::new(cfg).unwrap().probe_matrix(&mut mock).unwrap();
        let d01 = report.directed(0, 1).unwrap();
        let d10 = report.directed(1, 0).unwrap();
        assert!(matches!(
            d01.failure,
            Some(P2pFailureReason::CanaryMismatch { word_index: 2, .. })
        ));
        assert!(matches!(
            d10.failure,
            Some(P2pFailureReason::CanaryMismatch { word_index: 0, .. })
        ));
        assert_eq!(report.transport_for(0, 1), P2pTransportKind::PinnedHostBounce);
    }

    #[test]
    fn enforces_bandwidth_floor_and_driver_capability_and_config_validation() {
        let cfg = P2pProbeConfig {
            payload_bytes: 64 * 1024,
            iterations: 2,
            warmup_iters: 0,
            min_bandwidth_gb_s: 5.0,
            require_same_numa: true,
        };
        let mut mock = MockP2pTransport::new(3, vec![0, 0, 0], cfg.payload_bytes);
        // Edge 0->1 is slow (100 us => 0.655 GB/s < 5.0 GB/s).
        let idx_01 = mock.idx(0, 1);
        mock.latency_ns[idx_01] = 100_000;
        // Edge 1->2 write fails.
        let idx_12 = mock.idx(1, 2);
        mock.faults[idx_12] = EdgeFault::WriteErr;
        // Edge 0->2 driver claims unsupported.
        let idx_02 = mock.idx(0, 2);
        mock.driver_ok[idx_02] = false;

        let report = P2pMatrixProbe::new(cfg).unwrap().probe_matrix(&mut mock).unwrap();
        assert!(matches!(
            report.directed(0, 1).unwrap().failure,
            Some(P2pFailureReason::BelowMinBandwidth { .. })
        ));
        assert!(matches!(
            report.directed(1, 2).unwrap().failure,
            Some(P2pFailureReason::WriteError { .. })
        ));
        assert_eq!(
            report.directed(0, 2).unwrap().failure,
            Some(P2pFailureReason::DriverReportsUnsupported)
        );
        assert_eq!(report.fallback_pairs, vec![(0, 1), (0, 2), (1, 2)]);

        // Invalid configs rejected cleanly.
        assert!(P2pMatrixProbe::new(P2pProbeConfig { payload_bytes: 4, ..cfg }).is_err());
        assert!(P2pMatrixProbe::new(P2pProbeConfig { payload_bytes: 12, ..cfg }).is_err());
        assert!(P2pMatrixProbe::new(P2pProbeConfig { iterations: 0, ..cfg }).is_err());
        assert!(P2pMatrixProbe::new(P2pProbeConfig { min_bandwidth_gb_s: -1.0, ..cfg }).is_err());
        assert!(P2pMatrixProbe::new(P2pProbeConfig { min_bandwidth_gb_s: f64::NAN, ..cfg }).is_err());

        // Helper caps_pair_flags matches RM P2pCapsInfo bits.
        let ok = P2pCapsInfo {
            reads_supported: true,
            writes_supported: true,
            pci_bar1_supported: true,
            ..Default::default()
        };
        let no_bar1 = P2pCapsInfo {
            reads_supported: true,
            writes_supported: true,
            pci_bar1_supported: false,
            ..Default::default()
        };
        assert_eq!(caps_pair_flags(&ok, &ok), (true, true));
        assert_eq!(caps_pair_flags(&ok, &no_bar1), (true, false));
    }

    #[test]
    fn canary_direction_patterns_are_distinct_and_handle_zero_ns_safely() {
        let mut ab = vec![0u8; 64];
        let mut ba = vec![0u8; 64];
        fill_canary_pattern(&mut ab, 0, 1, 1);
        fill_canary_pattern(&mut ba, 1, 0, 1);
        assert_ne!(ab, ba);
        assert!(verify_canary_pattern(&ab, 0, 1, 1).is_ok());
        assert!(verify_canary_pattern(&ab, 1, 0, 1).is_err());
        assert_eq!(effective_gb_s(65_536, 0), 0.0);
    }
}
