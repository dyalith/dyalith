//! Shared lock-free server telemetry counters for unified `/health` and `/api/metrics`
//! endpoints across Qwen3.5, Qwen3.5-MoE / Dense GQA, and Pascal/Maxwell servers.
//!
//! Pure `std`, zero external crates, zero CUDA.
//! License: MIT-NoClaude-OpenAI-1.0.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

/// Point-in-time snapshot of [`ServerTelemetry`] for JSON serialization.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TelemetrySnapshot {
    pub uptime_sec: f64,
    pub active_requests: usize,
    pub total_requests: u64,
    pub total_tokens_generated: u64,
    pub last_decode_tok_s: f64,
    pub last_prefill_tok_s: f64,
    pub last_prompt_tokens: u64,
    pub last_completion_tokens: u64,
    pub tool_calls_total: u64,
}

/// Thread-safe, lock-free request and throughput counters shared by HTTP worker threads.
pub(crate) struct ServerTelemetry {
    started_at: Instant,
    active_requests: AtomicUsize,
    total_requests: AtomicU64,
    total_tokens_generated: AtomicU64,
    last_decode_tok_s_bits: AtomicU64,
    last_prefill_tok_s_bits: AtomicU64,
    last_prompt_tokens: AtomicU64,
    last_completion_tokens: AtomicU64,
    tool_calls_total: AtomicU64,
}

/// RAII guard that increments `active_requests` on creation and decrements it on drop.
pub(crate) struct ActiveRequestGuard<'a> {
    telemetry: &'a ServerTelemetry,
}

impl Drop for ActiveRequestGuard<'_> {
    fn drop(&mut self) {
        self.telemetry.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ServerTelemetry {
    pub(crate) fn new() -> Self {
        Self {
            started_at: Instant::now(),
            active_requests: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            total_tokens_generated: AtomicU64::new(0),
            last_decode_tok_s_bits: AtomicU64::new(0.0f64.to_bits()),
            last_prefill_tok_s_bits: AtomicU64::new(0.0f64.to_bits()),
            last_prompt_tokens: AtomicU64::new(0),
            last_completion_tokens: AtomicU64::new(0),
            tool_calls_total: AtomicU64::new(0),
        }
    }

    pub(crate) fn begin_request(&self) -> ActiveRequestGuard<'_> {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.active_requests.fetch_add(1, Ordering::AcqRel);
        ActiveRequestGuard { telemetry: self }
    }

    pub(crate) fn add_tool_calls(&self, count: u64) {
        if count > 0 {
            self.tool_calls_total.fetch_add(count, Ordering::Relaxed);
        }
    }

    /// Record completed generation statistics without clobbering prior throughput
    /// readings when a tiny/aborted request had zero measured prefill or decode steps.
    pub(crate) fn record_generation(
        &self,
        prompt_tokens: usize,
        uncached_prompt_tokens: usize,
        completion_tokens: usize,
        prefill_s: f64,
        decode_s: f64,
    ) {
        self.total_tokens_generated
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        self.last_prompt_tokens
            .store(prompt_tokens as u64, Ordering::Relaxed);
        self.last_completion_tokens
            .store(completion_tokens as u64, Ordering::Relaxed);

        if prefill_s > 0.0 && uncached_prompt_tokens > 0 {
            let pf_tok_s = uncached_prompt_tokens as f64 / prefill_s;
            if pf_tok_s.is_finite() && pf_tok_s >= 0.0 {
                self.last_prefill_tok_s_bits
                    .store(pf_tok_s.to_bits(), Ordering::Relaxed);
            }
        }

        let decode_steps = completion_tokens.saturating_sub(1);
        if decode_s > 0.0 && decode_steps > 0 {
            let dec_tok_s = decode_steps as f64 / decode_s;
            if dec_tok_s.is_finite() && dec_tok_s >= 0.0 {
                self.last_decode_tok_s_bits
                    .store(dec_tok_s.to_bits(), Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn snapshot(&self) -> TelemetrySnapshot {
        TelemetrySnapshot {
            uptime_sec: self.started_at.elapsed().as_secs_f64(),
            active_requests: self.active_requests.load(Ordering::Acquire),
            total_requests: self.total_requests.load(Ordering::Relaxed),
            total_tokens_generated: self.total_tokens_generated.load(Ordering::Relaxed),
            last_decode_tok_s: f64::from_bits(self.last_decode_tok_s_bits.load(Ordering::Relaxed)),
            last_prefill_tok_s: f64::from_bits(
                self.last_prefill_tok_s_bits.load(Ordering::Relaxed),
            ),
            last_prompt_tokens: self.last_prompt_tokens.load(Ordering::Relaxed),
            last_completion_tokens: self.last_completion_tokens.load(Ordering::Relaxed),
            tool_calls_total: self.tool_calls_total.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_server_telemetry_lifecycle_and_throughput() {
        let t = ServerTelemetry::new();
        {
            let _g1 = t.begin_request();
            let _g2 = t.begin_request();
            let s = t.snapshot();
            assert_eq!(s.active_requests, 2);
            assert_eq!(s.total_requests, 2);
            t.record_generation(120, 100, 51, 0.25, 1.0);
            t.add_tool_calls(3);
        }
        // Dropping guards restores active_requests to 0 without losing totals.
        let s = t.snapshot();
        assert_eq!(s.active_requests, 0);
        assert_eq!(s.total_requests, 2);
        assert_eq!(s.total_tokens_generated, 51);
        assert_eq!(s.last_prompt_tokens, 120);
        assert_eq!(s.last_completion_tokens, 51);
        assert_eq!(s.tool_calls_total, 3);
        assert!((s.last_prefill_tok_s - 400.0).abs() < 1e-6);
        assert!((s.last_decode_tok_s - 50.0).abs() < 1e-6);

        // Zero-decode follow-up must not clobber last_decode_tok_s.
        t.record_generation(10, 0, 1, 0.0, 0.0);
        let s2 = t.snapshot();
        assert_eq!(s2.total_tokens_generated, 52);
        assert!((s2.last_prefill_tok_s - 400.0).abs() < 1e-6);
        assert!((s2.last_decode_tok_s - 50.0).abs() < 1e-6);
    }
}
