//! Classic btop/htop-style ANSI terminal UI renderer for Dyalith.
//! Uses clean Unicode box drawing, 2x4 Braille waveforms, fractional core meters,
//! and authentic classic terminal colors (no neon AI-slop styling).

use std::collections::VecDeque;

use crate::braille::{render_bar_parts, render_braille_graph, render_sparkline};
use crate::http::{is_ds4_engine, HealthSnapshot, MetricsSnapshot, RecentRequest};
use crate::sysinfo::{CpuSnapshot, GpuApp, GpuStat, MemInfo, ProcProof};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MonitorState {
    /// State A: HTTP server listening & `/api/metrics` OK (local or explicit/remote/fallback).
    Online,
    /// State B: A `dyalith --serve*` process is alive in `/proc`, loading weights before binding TCP or `/health` ready.
    Booting,
    /// State C: A non-server `dyalith` CLI/benchmark process is alive in `/proc`.
    CliActive,
    /// State D: No local `dyalith` process running and no server responding.
    #[default]
    Idle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Theme {
    Classic,
    Gruvbox,
    Mono,
}

impl Theme {
    pub fn next(self) -> Self {
        match self {
            Theme::Classic => Theme::Gruvbox,
            Theme::Gruvbox => Theme::Mono,
            Theme::Mono => Theme::Classic,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Theme::Classic => "classic",
            Theme::Gruvbox => "gruvbox",
            Theme::Mono => "mono",
        }
    }

    fn border(self) -> &'static str {
        match self {
            Theme::Classic => "\x1b[38;5;240m",
            Theme::Gruvbox => "\x1b[38;5;243m",
            Theme::Mono => "\x1b[38;5;240m",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Theme::Classic => "\x1b[1;38;5;254m",
            Theme::Gruvbox => "\x1b[1;38;5;223m",
            Theme::Mono => "\x1b[1;38;5;255m",
        }
    }

    fn text(self) -> &'static str {
        match self {
            Theme::Classic => "\x1b[38;5;252m",
            Theme::Gruvbox => "\x1b[38;5;223m",
            Theme::Mono => "\x1b[38;5;252m",
        }
    }

    fn track(self) -> &'static str {
        match self {
            Theme::Classic => "\x1b[38;5;237m",
            Theme::Gruvbox => "\x1b[38;5;238m",
            Theme::Mono => "\x1b[38;5;237m",
        }
    }

    fn dim(self) -> &'static str {
        match self {
            Theme::Classic => "\x1b[38;5;245m",
            Theme::Gruvbox => "\x1b[38;5;246m",
            Theme::Mono => "\x1b[38;5;244m",
        }
    }

    fn ok(self) -> &'static str {
        match self {
            Theme::Classic => "\x1b[38;5;71m",  // classic muted terminal green
            Theme::Gruvbox => "\x1b[38;5;142m", // gruvbox olive green
            Theme::Mono => "\x1b[1;38;5;255m",
        }
    }

    fn warn(self) -> &'static str {
        match self {
            Theme::Classic => "\x1b[38;5;179m", // classic terminal amber
            Theme::Gruvbox => "\x1b[38;5;214m", // gruvbox yellow
            Theme::Mono => "\x1b[38;5;250m",
        }
    }

    fn hot(self) -> &'static str {
        match self {
            Theme::Classic => "\x1b[38;5;167m", // muted terminal red
            Theme::Gruvbox => "\x1b[38;5;167m",
            Theme::Mono => "\x1b[1;38;5;255m",
        }
    }

    fn accent(self) -> &'static str {
        match self {
            Theme::Classic => "\x1b[38;5;74m",  // calm steel-blue (htop/btop style)
            Theme::Gruvbox => "\x1b[38;5;109m", // gruvbox aqua
            Theme::Mono => "\x1b[38;5;253m",
        }
    }

    fn load_color(self, pct: f64) -> &'static str {
        if pct >= 85.0 {
            self.hot()
        } else if pct >= 55.0 {
            self.warn()
        } else if pct >= 10.0 {
            self.ok()
        } else {
            self.dim()
        }
    }

    fn temp_color(self, temp_c: u32) -> &'static str {
        if temp_c >= 78 {
            self.hot()
        } else if temp_c >= 70 {
            self.warn()
        } else {
            self.ok()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphMode {
    Auto,
    Decode,
    Prefill,
}

impl GraphMode {
    pub fn next(self) -> Self {
        match self {
            GraphMode::Auto => GraphMode::Prefill,
            GraphMode::Prefill => GraphMode::Decode,
            GraphMode::Decode => GraphMode::Auto,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            GraphMode::Auto => "auto",
            GraphMode::Decode => "dec",
            GraphMode::Prefill => "pf",
        }
    }
}

pub struct History {
    pub tok_s: VecDeque<f64>,
    pub prefill_tok_s: VecDeque<f64>,
    pub gpu_avg: VecDeque<f64>,
    pub gpu_vram_peak_pct: VecDeque<f64>,
    pub gpu_each: [VecDeque<f64>; 4],
    pub hit_pct: VecDeque<f64>,
    pub cpu_avx: VecDeque<f64>,
    pub peak_tok_s: f64,
    pub peak_prefill_tok_s: f64,
    pub peak_hit_pct: f64,
    pub min_cold: f64,
    max_len: usize,
}

impl History {
    pub fn new(max_len: usize) -> Self {
        Self {
            tok_s: VecDeque::with_capacity(max_len),
            prefill_tok_s: VecDeque::with_capacity(max_len),
            gpu_avg: VecDeque::with_capacity(max_len),
            gpu_vram_peak_pct: VecDeque::with_capacity(max_len),
            gpu_each: [
                VecDeque::with_capacity(max_len),
                VecDeque::with_capacity(max_len),
                VecDeque::with_capacity(max_len),
                VecDeque::with_capacity(max_len),
            ],
            hit_pct: VecDeque::with_capacity(max_len),
            cpu_avx: VecDeque::with_capacity(max_len),
            peak_tok_s: 0.0,
            peak_prefill_tok_s: 0.0,
            peak_hit_pct: 0.0,
            min_cold: 999.0,
            max_len,
        }
    }

    pub fn clear(&mut self) {
        self.tok_s.clear();
        self.prefill_tok_s.clear();
        self.gpu_avg.clear();
        self.gpu_vram_peak_pct.clear();
        for g in &mut self.gpu_each {
            g.clear();
        }
        self.hit_pct.clear();
        self.cpu_avx.clear();
        self.peak_tok_s = 0.0;
        self.peak_prefill_tok_s = 0.0;
        self.peak_hit_pct = 0.0;
        self.min_cold = 999.0;
    }

    pub fn push(
        &mut self,
        live_tok_s: f64,
        live_prefill_tok_s: f64,
        gpus: &[GpuStat],
        hit_pct: f64,
        cold: f64,
        cpu_avx: f64,
        reqs: &[RecentRequest],
    ) {
        push_cap(&mut self.tok_s, live_tok_s, self.max_len);
        push_cap(&mut self.prefill_tok_s, live_prefill_tok_s, self.max_len);
        let avg_g = if gpus.is_empty() {
            0.0
        } else {
            gpus.iter().map(|g| g.util_pct).sum::<f64>() / gpus.len() as f64
        };
        let peak_vram_pct = gpus
            .iter()
            .filter(|g| g.mem_total_mib > 0)
            .map(|g| (100.0 * g.mem_used_mib as f64 / g.mem_total_mib as f64).clamp(0.0, 100.0))
            .fold(0.0_f64, f64::max);
        push_cap(&mut self.gpu_avg, avg_g, self.max_len);
        push_cap(&mut self.gpu_vram_peak_pct, peak_vram_pct, self.max_len);
        for (i, q) in self.gpu_each.iter_mut().enumerate() {
            let v = gpus.get(i).map(|g| g.util_pct).unwrap_or(0.0);
            push_cap(q, v, self.max_len);
        }
        push_cap(&mut self.hit_pct, hit_pct, self.max_len);
        push_cap(&mut self.cpu_avx, cpu_avx, self.max_len);

        if live_tok_s > self.peak_tok_s {
            self.peak_tok_s = live_tok_s;
        }
        if live_prefill_tok_s > self.peak_prefill_tok_s {
            self.peak_prefill_tok_s = live_prefill_tok_s;
        }
        if hit_pct > self.peak_hit_pct {
            self.peak_hit_pct = hit_pct;
        }
        if cold > 0.0 && cold < self.min_cold {
            self.min_cold = cold;
        }
        for r in reqs {
            if r.decode_tok_s > self.peak_tok_s {
                self.peak_tok_s = r.decode_tok_s;
            }
            if r.prefill_tok_s > self.peak_prefill_tok_s {
                self.peak_prefill_tok_s = r.prefill_tok_s;
            }
            let rh = r.gpu_hit * 100.0;
            if rh > self.peak_hit_pct {
                self.peak_hit_pct = rh;
            }
            if r.cold_per_l > 0.0 && r.gen_tok >= 32 && r.cold_per_l < self.min_cold {
                self.min_cold = r.cold_per_l;
            }
        }
    }
}

fn push_cap(q: &mut VecDeque<f64>, v: f64, cap: usize) {
    if q.len() >= cap {
        q.pop_front();
    }
    q.push_back(v);
}

pub struct FrameState<'a> {
    pub width: usize,
    pub height: usize,
    pub theme: Theme,
    pub graph_mode: GraphMode,
    pub interval_ms: u64,
    pub state: MonitorState,
    pub explicit_url: bool,
    pub uptime_sec: f64,
    pub endpoint: &'a str,
    pub err: Option<&'a str>,
    pub health: &'a HealthSnapshot,
    pub metrics: &'a MetricsSnapshot,
    pub reqs: &'a [RecentRequest],
    pub gpus: &'a [GpuStat],
    pub gpu_apps: &'a [GpuApp],
    pub cpu: &'a CpuSnapshot,
    pub mem: &'a MemInfo,
    pub proc_proof: &'a ProcProof,
    pub live_tok_s: f64,
    pub live_prefill_tok_s: f64,
    pub hist: &'a History,
}

/// Render a full screen frame into a single ANSI string (zero flicker, synchronized output).
pub fn render_frame(st: &FrameState<'_>) -> String {
    let w = st.width.max(88);
    let h = st.height.max(26);
    let th = st.theme;

    // Distribute vertical height across 4 bands:
    //  - Header: 1 row
    //  - Row 1 (Inference + GPUs): ~30% (min 10, max 14)
    //  - Row 2 (CPU + Context/Telemetry): ~36% (min 11, max 16)
    //  - Row 3 (Recent Requests / Status): remaining rows
    let avail_h = h.saturating_sub(1);
    let r1_h = ((avail_h * 30) / 100).clamp(10, 14).min(avail_h.saturating_sub(12));
    let r2_h = ((avail_h * 36) / 100).clamp(11, 16).min(avail_h.saturating_sub(r1_h + 6));
    let r3_h = avail_h.saturating_sub(r1_h + r2_h);

    let left_w = (w * 54) / 100;
    let right_w = w.saturating_sub(left_w);

    let mut lines: Vec<String> = Vec::with_capacity(h);

    // ---- Row 0: Header ----
    lines.push(render_header(st, w));

    // ---- Row 1: Left=Inference Graph & Stats | Right=GPUs ----
    let p_inf = render_inference_panel(st, left_w, r1_h);
    let p_gpu = render_gpu_panel(st, right_w, r1_h);
    for (l, r) in p_inf.into_iter().zip(p_gpu.into_iter()) {
        lines.push(format!("{l}{r}"));
    }

    // ---- Row 2: Left=CPU 43+1 & Memory | Right=Context Slots & Expert Pool ----
    let r2_lw = w / 2;
    let r2_rw = w - r2_lw;
    let p_cpu = render_cpu_mem_panel(st, r2_lw, r2_h);
    let p_ctx = render_ctx_expert_panel(st, r2_rw, r2_h);
    for (l, r) in p_cpu.into_iter().zip(p_ctx.into_iter()) {
        lines.push(format!("{l}{r}"));
    }

    // ---- Row 3: Full-Width Recent Requests ----
    let p_req = render_requests_panel(st, w, r3_h);
    lines.extend(p_req);

    // Assemble into one synchronized-update frame string.
    let mut out = String::with_capacity(w * h * 2);
    out.push_str("\x1b[?2026h\x1b[H");
    for (idx, line) in lines.iter().take(h).enumerate() {
        out.push_str(line);
        out.push_str("\x1b[0m\x1b[K");
        if idx + 1 < h {
            out.push_str("\r\n");
        }
    }
    // Clear any leftover rows if terminal grew.
    for _ in lines.len()..h {
        out.push_str("\r\n\x1b[0m\x1b[K");
    }
    out.push_str(th.text());
    out.push_str("\x1b[0m\x1b[?2026l");
    out
}

fn effective_engine<'a>(st: &'a FrameState<'a>) -> &'a str {
    if !st.metrics.engine.is_empty() {
        &st.metrics.engine
    } else {
        &st.health.engine
    }
}

fn is_ds4_view(st: &FrameState<'_>) -> bool {
    if st.state != MonitorState::Online || st.err.is_some() {
        return false;
    }
    is_ds4_engine(effective_engine(st))
}

fn fmt_gpu_app(app: &GpuApp) -> String {
    if app.mem_used_mib > 0 {
        format!(
            "{} (pid {} · {:.1} GiB)",
            app.name,
            app.pid,
            app.mem_used_mib as f64 / 1024.0
        )
    } else {
        format!("{} (pid {})", app.name, app.pid)
    }
}

fn endpoint_port_label(endpoint: &str) -> String {
    let stripped = endpoint
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    if stripped.is_empty() {
        return String::new();
    }
    if let Some((_, port)) = stripped.rsplit_once(':') {
        if port.chars().all(|c| c.is_ascii_digit()) && !port.is_empty() {
            return format!(":{port}");
        }
    }
    stripped.to_string()
}

fn resolved_model_name<'a>(st: &'a FrameState<'a>) -> &'a str {
    if st.state == MonitorState::Online && st.err.is_none() {
        if !st.metrics.model.is_empty() {
            return &st.metrics.model;
        }
        if !st.health.model.is_empty() {
            return &st.health.model;
        }
    }
    if !st.proc_proof.model_hint.is_empty() {
        return &st.proc_proof.model_hint;
    }
    match st.state {
        MonitorState::Idle => "auto-scan",
        MonitorState::Booting | MonitorState::CliActive => {
            if !st.proc_proof.comm.is_empty() {
                &st.proc_proof.comm
            } else {
                "dyalith"
            }
        }
        MonitorState::Online => "Dyalith",
    }
}

fn build_header_left(st: &FrameState<'_>, model_override: &str) -> String {
    let th = st.theme;
    let sep = format!(" {}·{} ", th.dim(), th.text());
    let up = fmt_uptime(st.uptime_sec);

    match st.state {
        MonitorState::Online => {
            let tp = if st.metrics.tp > 0 {
                st.metrics.tp
            } else {
                st.health.tp
            };
            let pid_str = st
                .proc_proof
                .pid
                .map(|p| format!("pid={p}"))
                .unwrap_or_else(|| "pid=remote".to_string());
            let port_lbl = endpoint_port_label(st.endpoint);
            let status_str = if let Some(e) = st.err {
                format!("{}ERR: {}{}", th.hot(), truncate_chars(e, 20), th.text())
            } else if st.metrics.active_prefill_total > 0 {
                let pct = 100.0 * (st.metrics.active_prefill_done as f64)
                    / (st.metrics.active_prefill_total.max(1) as f64);
                format!("{}ONLINE (PF {:.0}%){}", th.warn(), pct.clamp(0.0, 100.0), th.text())
            } else if st.metrics.active_requests > 0 {
                format!(
                    "{}ONLINE (DEC B={}){}",
                    th.ok(),
                    st.metrics.active_batch_size.max(1),
                    th.text()
                )
            } else if !is_ds4_view(st) && !(st.metrics.engine_ready || st.health.engine_ready) {
                format!("{}ONLINE (WARMING){}", th.warn(), th.text())
            } else {
                format!("{}ONLINE{}", th.ok(), th.text())
            };

            let mut parts: Vec<String> = vec![
                format!(" {}dyatop{}", th.title(), th.text()),
                model_override.to_string(),
            ];
            if tp > 0 {
                parts.push(format!("{}TP={tp}{}", th.accent(), th.text()));
            }
            parts.push(pid_str);
            if !port_lbl.is_empty() {
                parts.push(format!("{}{}{}", th.accent(), port_lbl, th.text()));
            }
            parts.push(status_str);
            parts.push(format!("up {up}"));
            parts.join(&sep)
        }
        MonitorState::Booting => {
            let pid_str = st
                .proc_proof
                .pid
                .map(|p| format!("pid={p}"))
                .unwrap_or_else(|| "pid=?".to_string());
            let parts = [
                format!(" {}dyatop{}", th.title(), th.text()),
                model_override.to_string(),
                pid_str,
                format!("{}BOOTING (loading weights…){}", th.warn(), th.text()),
                format!("up {up}"),
            ];
            parts.join(&sep)
        }
        MonitorState::CliActive => {
            let pid_str = st
                .proc_proof
                .pid
                .map(|p| format!("pid={p}"))
                .unwrap_or_else(|| "pid=?".to_string());
            let cm_col = if st.proc_proof.cuda_maps == 0 {
                th.ok()
            } else {
                th.hot()
            };
            let parts = [
                format!(" {}dyatop{}", th.title(), th.text()),
                model_override.to_string(),
                pid_str,
                format!("{}CLI ACTIVE{}", th.ok(), th.text()),
                format!("{}cuda_maps={}{}", cm_col, st.proc_proof.cuda_maps, th.text()),
                format!("up {up}"),
            ];
            parts.join(&sep)
        }
        MonitorState::Idle => {
            if st.explicit_url && st.err.is_some() {
                let e = st.err.unwrap_or("");
                let status = if e.contains("connect") {
                    format!("{}OFFLINE ({}){}", th.warn(), truncate_chars(st.endpoint, 28), th.text())
                } else {
                    format!("{}ERR: {}{}", th.hot(), truncate_chars(e, 24), th.text())
                };
                let parts = [
                    format!(" {}dyatop{}", th.title(), th.text()),
                    status,
                    format!("up {up}"),
                ];
                parts.join(&sep)
            } else {
                let parts = [
                    format!(" {}dyatop{}", th.title(), th.text()),
                    "auto-scan".to_string(),
                    format!("{}IDLE (no dyalith process){}", th.dim(), th.text()),
                    format!("up {up}"),
                ];
                parts.join(&sep)
            }
        }
    }
}

fn render_header(st: &FrameState<'_>, w: usize) -> String {
    let th = st.theme;
    let raw_model = resolved_model_name(st);
    let left_full = build_header_left(st, raw_model);

    let full_right = format!(
        " {}│{}  {}{}ms  [g:{}] [t:{}] [+/-] [r] [q]{} ",
        th.dim(),
        th.text(),
        th.dim(),
        st.interval_ms,
        st.graph_mode.name(),
        th.name(),
        "\x1b[0m"
    );
    let short_right = format!(
        " {}│{}  {}{}ms{} ",
        th.dim(),
        th.text(),
        th.dim(),
        st.interval_ms,
        "\x1b[0m"
    );

    let (chosen_left, chosen_right) = if vis_len(&left_full) + vis_len(&full_right) <= w {
        (left_full, full_right)
    } else if vis_len(&left_full) + vis_len(&short_right) <= w {
        (left_full, short_right)
    } else {
        let rw = vis_len(&short_right);
        let max_left = w.saturating_sub(rw);
        let excess = vis_len(&left_full).saturating_sub(max_left);
        let model_len = raw_model.chars().count();
        let target_model_len = model_len.saturating_sub(excess + 1).max(6);
        let compact_model = if model_len > target_model_len {
            let prefix: String = raw_model.chars().take(target_model_len.saturating_sub(1)).collect();
            format!("{prefix}…")
        } else {
            raw_model.to_string()
        };
        let mut compacted = build_header_left(st, &compact_model);
        if vis_len(&compacted) > max_left {
            compacted = fit_ansi_width(&compacted, max_left);
        }
        (compacted, short_right)
    };

    let lw = vis_len(&chosen_left);
    let rw = vis_len(&chosen_right);
    let pad = w.saturating_sub(lw + rw);
    format!(
        "\x1b[48;5;234m{}{}{}\x1b[0m",
        chosen_left,
        " ".repeat(pad),
        chosen_right
    )
}

fn render_inference_panel(st: &FrameState<'_>, w: usize, h: usize) -> Vec<String> {
    let th = st.theme;
    let inner_w = w.saturating_sub(2);
    let inner_h = h.saturating_sub(2);
    let m = st.metrics;

    // Non-Online states: render live hardware/activity panel instead of zeroed tok/s!
    if st.state != MonitorState::Online {
        let mut rows = Vec::with_capacity(inner_h);
        let (panel_title, hdr_right, vals, g_label, g_col) = match st.state {
            MonitorState::Booting => {
                let (peak_used, peak_tot) = st
                    .gpus
                    .iter()
                    .max_by_key(|g| g.mem_used_mib)
                    .map(|g| (g.mem_used_mib, g.mem_total_mib))
                    .unwrap_or((0, 0));
                let pid = st.proc_proof.pid.unwrap_or(0);
                rows.push(format!(
                    " {}BOOTING{} loading weights…  {}│{}  pid={}  {}│{}  rss={:.1} GiB",
                    th.warn(),
                    th.text(),
                    th.dim(),
                    th.text(),
                    pid,
                    th.dim(),
                    th.text(),
                    st.proc_proof.rss_gib,
                ));
                if inner_h > 1 {
                    let cm_col = if st.proc_proof.cuda_maps == 0 { th.ok() } else { th.hot() };
                    rows.push(format!(
                        " {}cuda_maps={}{}  nv_fds={}  {}│{}  VRAM pk {}/{} MiB",
                        cm_col,
                        st.proc_proof.cuda_maps,
                        th.text(),
                        st.proc_proof.nvidia_fds,
                        th.dim(),
                        th.text(),
                        peak_used,
                        peak_tot,
                    ));
                }
                let v: Vec<f64> = st.hist.gpu_vram_peak_pct.iter().copied().collect();
                (
                    "Startup · Peak VRAM Fill %",
                    format!("{peak_used}/{peak_tot} MiB"),
                    v,
                    "vram",
                    th.warn(),
                )
            }
            MonitorState::CliActive => {
                let pid = st.proc_proof.pid.unwrap_or(0);
                let cm_col = if st.proc_proof.cuda_maps == 0 { th.ok() } else { th.hot() };
                rows.push(format!(
                    " {}CLI ACTIVE{} {}  {}│{}  pid={}",
                    th.ok(),
                    th.text(),
                    truncate_chars(resolved_model_name(st), inner_w.saturating_sub(28).max(8)),
                    th.dim(),
                    th.text(),
                    pid,
                ));
                if inner_h > 1 {
                    rows.push(format!(
                        " {}cuda_maps={}{}  nv_fds={}  rss={:.1} GiB  gpus={}",
                        cm_col,
                        st.proc_proof.cuda_maps,
                        th.text(),
                        st.proc_proof.nvidia_fds,
                        st.proc_proof.rss_gib,
                        st.proc_proof.gpus_hint.as_deref().unwrap_or("auto"),
                    ));
                }
                let v: Vec<f64> = st.hist.gpu_avg.iter().copied().collect();
                let cur = v.last().copied().unwrap_or(0.0);
                (
                    "CLI Run · GPU Activity %",
                    format!("gpu {cur:.0}% · cpu {:.0}%", st.cpu.total_pct),
                    v,
                    "util",
                    th.ok(),
                )
            }
            MonitorState::Idle => {
                rows.push(format!(
                    " {}IDLE{} no local dyalith process  {}│{}  auto-scan active",
                    th.dim(),
                    th.text(),
                    th.dim(),
                    th.text(),
                ));
                if inner_h > 1 {
                    if let Some(app) = st.gpu_apps.first() {
                        rows.push(format!(
                            " {}GPU busy:{} {}",
                            th.warn(),
                            th.text(),
                            fmt_gpu_app(app)
                        ));
                    } else {
                        rows.push(format!(
                            " {}gpus{} {} detected  {}│{}  no active compute apps",
                            th.dim(),
                            th.text(),
                            st.gpus.len(),
                            th.dim(),
                            th.text(),
                        ));
                    }
                }
                let v: Vec<f64> = st.hist.gpu_avg.iter().copied().collect();
                let cur = v.last().copied().unwrap_or(0.0);
                (
                    "Host Activity · GPU Avg %",
                    format!("gpu {cur:.0}% · cpu {:.0}%", st.cpu.total_pct),
                    v,
                    "util",
                    th.accent(),
                )
            }
            MonitorState::Online => unreachable!(),
        };

        let gh = inner_h.saturating_sub(rows.len());
        if gh >= 2 && inner_w > 12 {
            let gw = inner_w.saturating_sub(7);
            let graph = render_braille_graph(&vals, gw, gh, 0.0, 100.0);
            for (ri, gline) in graph.into_iter().enumerate() {
                let label = if ri == 0 {
                    "100%┤".to_string()
                } else if ri + 1 == gh {
                    "  0%┤".to_string()
                } else if ri == gh / 2 {
                    format!("{g_label:>4}│")
                } else {
                    "    │".to_string()
                };
                rows.push(format!(" {}{}{}{}{}", th.dim(), label, g_col, gline, th.text()));
            }
        }
        return box_panel(panel_title, &hdr_right, &rows, w, h, th);
    }

    let is_prefilling = m.active_prefill_total > 0;
    let show_prefill_graph = match st.graph_mode {
        GraphMode::Auto => is_prefilling,
        GraphMode::Prefill => true,
        GraphMode::Decode => false,
    };

    let dec_disp = if st.live_tok_s >= 1.5 {
        st.live_tok_s
    } else {
        m.last_decode_tok_s
    };
    let pf_disp = if st.live_prefill_tok_s >= 5.0 {
        st.live_prefill_tok_s
    } else {
        m.last_prefill_tok_s
    };
    let pf_peak = st.hist.peak_prefill_tok_s.max(m.last_prefill_tok_s);

    let (panel_title, hdr_right) = if show_prefill_graph {
        (
            if is_prefilling {
                "Inference · LIVE PREFILL tok/s"
            } else {
                "Inference · Prefill tok/s"
            },
            format!("pf {:.0} t/s · pk {:.0} · dec {:.1}", st.live_prefill_tok_s, pf_peak, st.live_tok_s),
        )
    } else {
        (
            "Inference · Decode & Prefill tok/s",
            format!("dec {:.1} · pk {:.1} · pf {:.0}", st.live_tok_s, st.hist.peak_tok_s, pf_disp),
        )
    };

    let mut rows = Vec::with_capacity(inner_h);
    let ds4 = is_ds4_view(st);

    // Line 0: ALWAYS show BOTH Decode and Prefill clearly (responsive for narrow widths!)
    let line0 = if ds4 && inner_w >= 82 {
        format!(
            " {}dec{} {}{:5.1}{} (pk {:4.1}) {}│{} {}pf{} {}{:6.0} t/s{} (pk {:4.0}) {}│{} {}acc{} {}{:.2}x{} {}│{} {}req{} {} ({} tok)",
            th.dim(),
            th.text(),
            if dec_disp >= 45.0 { th.ok() } else { th.accent() },
            dec_disp,
            th.text(),
            st.hist.peak_tok_s,
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            if is_prefilling { th.warn() } else if pf_disp >= 1000.0 { th.ok() } else { th.accent() },
            pf_disp,
            th.text(),
            pf_peak,
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            th.warn(),
            m.last_dspark_avg_accept,
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            m.total_requests,
            fmt_commas(m.total_tokens_generated),
        )
    } else if ds4 && inner_w >= 62 {
        format!(
            " {}dec{} {}{:4.1}{} {}│{} {}pf{} {}{:5.0}{} {}│{} {}acc{} {}{:.2}x{} {}│{} {}req{} {} ({})",
            th.dim(),
            th.text(),
            if dec_disp >= 45.0 { th.ok() } else { th.accent() },
            dec_disp,
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            if is_prefilling { th.warn() } else { th.accent() },
            pf_disp,
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            th.warn(),
            m.last_dspark_avg_accept,
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            m.total_requests,
            fmt_commas(m.total_tokens_generated),
        )
    } else if inner_w >= 78 {
        format!(
            " {}dec{} {}{:5.1}{} (pk {:4.1}) {}│{} {}pf{} {}{:5.0}{} (pk {:4.0}) {}│{} {}req{} {} ({}t)",
            th.dim(),
            th.text(),
            if dec_disp >= 20.0 { th.ok() } else { th.accent() },
            dec_disp,
            th.text(),
            st.hist.peak_tok_s,
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            if is_prefilling { th.warn() } else if pf_disp >= 500.0 { th.ok() } else { th.accent() },
            pf_disp,
            th.text(),
            pf_peak,
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            m.total_requests,
            fmt_commas(m.total_tokens_generated),
        )
    } else {
        format!(
            " {}dec{} {}{:4.1}{} {}│{} {}pf{} {}{:5.0}{} {}│{} {}req{} {} ({}t)",
            th.dim(),
            th.text(),
            if dec_disp >= 20.0 { th.ok() } else { th.accent() },
            dec_disp,
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            if is_prefilling { th.warn() } else { th.accent() },
            pf_disp,
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            m.total_requests,
            fmt_commas(m.total_tokens_generated),
        )
    };
    rows.push(line0);

    // Line 1: During live prefill show crisp live progress bar + ETA; otherwise engine-specific summary
    if inner_h > 1 {
        if is_prefilling {
            let frac = (m.active_prefill_done as f64 / m.active_prefill_total.max(1) as f64).clamp(0.0, 1.0);
            let rem_toks = m.active_prefill_total.saturating_sub(m.active_prefill_done);
            let eta_s = if st.live_prefill_tok_s >= 10.0 {
                (rem_toks as f64 / st.live_prefill_tok_s) as u64
            } else {
                0
            };
            let eta_str = if eta_s >= 60 {
                format!("{}m{:02}s", eta_s / 60, eta_s % 60)
            } else {
                format!("{eta_s}s")
            };
            let pbar_w = inner_w.saturating_sub(58).clamp(6, 38);
            let (pbf, pbt) = render_bar_parts(frac, pbar_w);
            rows.push(format!(
                " {}PREFILL{} {}{}{}{}{} {:>7}/{:<7} ({:4.1}%) {:5.0} t/s ETA {}",
                th.warn(),
                th.text(),
                th.warn(),
                pbf,
                th.track(),
                pbt,
                th.text(),
                fmt_commas(m.active_prefill_done),
                fmt_commas(m.active_prefill_total),
                frac * 100.0,
                st.live_prefill_tok_s,
                eta_str,
            ));
        } else if ds4 {
            let p50 = m.decode_jitter_p50_us / 1000.0;
            let p99 = m.decode_jitter_p99_us / 1000.0;
            let ratio = if p50 > 0.1 { p99 / p50 } else { 0.0 };
            rows.push(format!(
                " {}jit{} p50={:4.1} p99={:5.1}ms ({:.2}x) {}│{} {}ttft{} {:.0}ms {}│{} {}tree{} {} ({:.1}n/{:.2}a) {}│{} {}ced{} {}({}K) {}suf{} {}",
                th.dim(),
                th.text(),
                p50,
                p99,
                ratio,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                m.last_ttft_ms,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                fmt_commas(m.tree_spec_steps),
                m.tree_spec_avg_nodes,
                m.tree_spec_avg_accept,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                m.warm_ced_inline_runs,
                m.warm_ced_skipped_toks / 1000,
                th.dim(),
                th.text(),
                m.total_suffix_hits,
            ));
        } else {
            let eng = effective_engine(st);
            let arch = if !m.arch.is_empty() {
                m.arch.as_str()
            } else if !st.health.arch.is_empty() {
                st.health.arch.as_str()
            } else {
                "-"
            };
            let tp = if m.tp > 0 { m.tp } else { st.health.tp };
            let ar = if !m.allreduce.is_empty() {
                m.allreduce.as_str()
            } else if !st.health.allreduce.is_empty() {
                st.health.allreduce.as_str()
            } else {
                "-"
            };
            let kv = if !m.kv_mode.is_empty() {
                m.kv_mode.as_str()
            } else if !st.health.kv_mode.is_empty() {
                st.health.kv_mode.as_str()
            } else {
                "auto"
            };
            rows.push(format!(
                " {}eng{} {} {}│{} {}arch{} {} {}│{} {}TP={}{} {}│{} {}ar{} {} {}│{} {}kv{} {} {}│{} {}zero_cuda={}{}",
                th.dim(),
                th.text(),
                if eng.is_empty() { "-" } else { eng },
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                arch,
                th.dim(),
                th.text(),
                th.accent(),
                tp,
                th.text(),
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                ar,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                kv,
                th.dim(),
                th.text(),
                if m.zero_cuda || st.health.zero_cuda { th.ok() } else { th.dim() },
                m.zero_cuda || st.health.zero_cuda,
                th.text(),
            ));
        }
    }

    // Remaining rows: Braille waveform (live prefill tok/s during prefill, decode tok/s otherwise)
    let gh = inner_h.saturating_sub(rows.len());
    if gh >= 2 && inner_w > 12 {
        let gw = inner_w.saturating_sub(7);
        let (vals, ymax_ceil): (Vec<f64>, f64) = if show_prefill_graph {
            let v: Vec<f64> = st.hist.prefill_tok_s.iter().copied().collect();
            let raw_max = v.iter().copied().fold(1000.0_f64, f64::max).max(1000.0);
            (v, ((raw_max / 500.0).ceil() * 500.0).min(8000.0))
        } else {
            let v: Vec<f64> = st.hist.tok_s.iter().copied().collect();
            let raw_max = v.iter().copied().fold(60.0_f64, f64::max).max(60.0);
            (v, ((raw_max / 20.0).ceil() * 20.0).min(160.0))
        };
        let graph = render_braille_graph(&vals, gw, gh, 0.0, ymax_ceil);
        for (ri, gline) in graph.into_iter().enumerate() {
            let label = if ri == 0 {
                format!("{:4.0}┤", ymax_ceil)
            } else if ri + 1 == gh {
                "   0┤".to_string()
            } else if ri == gh / 2 {
                format!("{:4.0}┤", ymax_ceil / 2.0)
            } else {
                "    │".to_string()
            };
            let gcol = if show_prefill_graph {
                if ri == 0 { th.hot() } else if ri * 2 < gh { th.warn() } else { th.ok() }
            } else if ri == 0 {
                th.warn()
            } else if ri * 2 < gh {
                th.ok()
            } else {
                th.accent()
            };
            rows.push(format!(" {}{}{}{}{}", th.dim(), label, gcol, gline, th.text()));
        }
    }

    box_panel(panel_title, &hdr_right, &rows, w, h, th)
}

fn render_gpu_panel(st: &FrameState<'_>, w: usize, h: usize) -> Vec<String> {
    let th = st.theme;
    let inner_w = w.saturating_sub(2);
    let inner_h = h.saturating_sub(2);

    let total_pwr: f64 = st.gpus.iter().map(|g| g.power_w).sum();
    let total_ecc: u64 = st.gpus.iter().map(|g| g.ecc_uncorr).sum();
    let avg_u = if st.gpus.is_empty() {
        0.0
    } else {
        st.gpus.iter().map(|g| g.util_pct).sum::<f64>() / st.gpus.len() as f64
    };
    let hdr_right = if inner_w < 58 {
        format!("{:.0}% · {:.0}W · E:{}", avg_u, total_pwr, total_ecc)
    } else {
        format!("{:.0}% avg · {:.0}W · ECC {}", avg_u, total_pwr, total_ecc)
    };

    let mut rows = Vec::with_capacity(inner_h);
    let compact = inner_w < 58;
    let bar_w = if compact {
        inner_w.saturating_sub(36).clamp(4, 10)
    } else {
        inner_w.saturating_sub(54).clamp(6, 20)
    };

    for (idx, g) in st.gpus.iter().take(4).enumerate() {
        let short_name = shorten_gpu_name(&g.name);
        let ucol = th.load_color(g.util_pct);
        let tcol = th.temp_color(g.temp_c);
        let (bf, bt) = render_bar_parts(g.util_pct / 100.0, bar_w);
        let ecc_col = if g.ecc_uncorr == 0 { th.ok() } else { th.hot() };
        let mut row = if compact {
            format!(
                " G{} {:<5} {}{}{}{}{} {:3.0}% {}{:5}M{} {}{:2}°{} {:3.0}W {}E:{}{}",
                g.idx,
                truncate_chars(&short_name, 5),
                ucol,
                bf,
                th.track(),
                bt,
                th.text(),
                g.util_pct,
                th.dim(),
                g.mem_used_mib,
                th.text(),
                tcol,
                g.temp_c,
                th.text(),
                g.power_w,
                ecc_col,
                g.ecc_uncorr,
                th.text(),
            )
        } else {
            format!(
                " G{} {:<6} {}{}{}{}{} {:3.0}% {}{:5}M{} {}{:2}°C{} {:3.0}W {:4}MHz {}E:{}{}",
                g.idx,
                short_name,
                ucol,
                bf,
                th.track(),
                bt,
                th.text(),
                g.util_pct,
                th.dim(),
                g.mem_used_mib,
                th.text(),
                tcol,
                g.temp_c,
                th.text(),
                g.power_w,
                g.sm_mhz,
                ecc_col,
                g.ecc_uncorr,
                th.text(),
            )
        };
        let used_cols = vis_len(&row);
        let spark_w = inner_w.saturating_sub(used_cols + 1);
        if spark_w >= 5 && idx < 4 {
            let svals: Vec<f64> = st.hist.gpu_each[idx].iter().copied().collect();
            row.push_str(&format!(
                " {}{}{}",
                th.accent(),
                render_sparkline(&svals, spark_w.min(18), 0.0, 100.0),
                th.text()
            ));
        }
        rows.push(row);
    }
    if st.gpus.is_empty() {
        rows.push(format!(" {}nvidia-smi unavailable{}", th.dim(), th.text()));
    }

    // Remaining vertical space: aggregate GPU utilization Braille graph with peak VRAM across GPUs!
    let (peak_used, peak_total) = st
        .gpus
        .iter()
        .max_by_key(|g| g.mem_used_mib)
        .map(|g| (g.mem_used_mib, g.mem_total_mib))
        .unwrap_or((0, 0));
    let gh = inner_h.saturating_sub(rows.len() + 1);
    if gh >= 2 && inner_w > 12 {
        let n_gpus = st.gpus.len();
        let vram_hdr = if n_gpus == 1 {
            format!(
                " {}GPU util % (0..100%)   VRAM {}/{} MiB{}",
                th.dim(),
                peak_used,
                peak_total,
                th.text()
            )
        } else if inner_w < 50 {
            format!(
                " {}{n_gpus}G avg%   VRAM {peak_used}/{peak_total}M pk{}",
                th.dim(),
                th.text()
            )
        } else {
            format!(
                " {}{n_gpus}-GPU avg util % (0..100%)  VRAM {peak_used}/{peak_total} MiB pk{}",
                th.dim(),
                th.text()
            )
        };
        rows.push(vram_hdr);
        let gw = inner_w.saturating_sub(7);
        let vals: Vec<f64> = st.hist.gpu_avg.iter().copied().collect();
        let graph = render_braille_graph(&vals, gw, gh, 0.0, 100.0);
        for (ri, gline) in graph.into_iter().enumerate() {
            let label = if ri == 0 {
                "100%┤"
            } else if ri + 1 == gh {
                "  0%┤"
            } else {
                "    │"
            };
            let gcol = if ri == 0 { th.warn() } else { th.ok() };
            rows.push(format!(" {}{}{}{}{}", th.dim(), label, gcol, gline, th.text()));
        }
    }

    let gpu_title = if inner_w < 58 && !st.gpus.is_empty() {
        let first_short = shorten_gpu_name(&st.gpus[0].name);
        format!("GPUs · {}× {}", st.gpus.len(), first_short)
    } else {
        format_gpu_panel_title(&st.gpus)
    };
    box_panel(&gpu_title, &hdr_right, &rows, w, h, th)
}

pub(crate) fn format_gpu_panel_title(gpus: &[GpuStat]) -> String {
    if gpus.is_empty() {
        return "GPUs · 0 CUDA".to_string();
    }
    let n = gpus.len();
    let raw = gpus[0].name.trim();
    let lower = raw.to_ascii_lowercase();
    let is_amd = lower.contains("amd")
        || lower.contains("instinct")
        || lower.contains("radeon")
        || lower.contains("mi350")
        || lower.contains("mi300")
        || lower.contains("mi250")
        || lower.contains("mi210")
        || lower.contains("mi50");
    if is_amd {
        let stripped = raw
            .strip_prefix("AMD ")
            .unwrap_or(raw)
            .trim();
        let label = if stripped.is_empty() { "AMD GPU" } else { stripped };
        return format!("GPUs · {n}× {label} (0 ROCm)");
    }
    let short = if lower.contains("v100") || lower.contains("pg500") || lower.contains("volta") {
        "Volta PCIe".to_string()
    } else {
        let stripped = raw
            .strip_prefix("NVIDIA GeForce ")
            .or_else(|| raw.strip_prefix("NVIDIA "))
            .unwrap_or(raw)
            .trim();
        let is_bw = lower.contains("rtx 50")
            || lower.contains("rtx pro 6000")
            || lower.contains("b200")
            || lower.contains("gb20");
        if is_bw && !stripped.to_ascii_lowercase().contains("blackwell") {
            format!("Blackwell {stripped}")
        } else if stripped.is_empty() {
            "GPU".to_string()
        } else {
            stripped.to_string()
        }
    };
    format!("GPUs · {n}× {short} (0 CUDA)")
}

fn render_cpu_mem_panel(st: &FrameState<'_>, w: usize, h: usize) -> Vec<String> {
    let th = st.theme;
    let inner_w = w.saturating_sub(2);
    let inner_h = h.saturating_sub(2);
    let cpu = st.cpu;
    let mem = st.mem;

    let hdr_right = if inner_w < 60 {
        format!("tot {:4.1}% · AVX {:3.0}%", cpu.total_pct, cpu.avx_workers_pct)
    } else if inner_w < 74 {
        format!(
            "tot {:4.1}% · AVX {:3.0}% · IO0 {:2.0}% · SMT {:2.0}%",
            cpu.total_pct, cpu.avx_workers_pct, cpu.io_core0_pct, cpu.smt_pct
        )
    } else {
        format!(
            "tot {:4.1}% · AVX(43) {:4.1}% · IO0 {:3.1}% · SMT {:3.1}%",
            cpu.total_pct, cpu.avx_workers_pct, cpu.io_core0_pct, cpu.smt_pct
        )
    };

    let mut rows = Vec::with_capacity(inner_h);

    // Bucket summary line (compact cleanly on narrow panels)
    if inner_w >= 62 {
        rows.push(format!(
            " {}43×AVX512{} {}{:5.1}%{}  {}4×DRV{} {}{:5.1}%{}  {}Core0(IO){} {}{:4.1}%{}  {}SMT{} {}{:4.1}%{}",
            th.dim(),
            th.text(),
            th.load_color(cpu.avx_workers_pct),
            cpu.avx_workers_pct,
            th.text(),
            th.dim(),
            th.text(),
            th.load_color(cpu.gpu_drv_pct),
            cpu.gpu_drv_pct,
            th.text(),
            th.dim(),
            th.text(),
            th.load_color(cpu.io_core0_pct),
            cpu.io_core0_pct,
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            cpu.smt_pct,
            th.text(),
        ));
    } else {
        rows.push(format!(
            " {}AVX{} {}{:4.1}%{} {}│{} {}DRV{} {}{:4.1}%{} {}│{} {}IO0{} {}{:4.1}%{} {}│{} {}SMT{} {}{:4.1}%{}",
            th.dim(),
            th.text(),
            th.load_color(cpu.avx_workers_pct),
            cpu.avx_workers_pct,
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            th.load_color(cpu.gpu_drv_pct),
            cpu.gpu_drv_pct,
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            th.load_color(cpu.io_core0_pct),
            cpu.io_core0_pct,
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            th.dim(),
            cpu.smt_pct,
            th.text(),
        ));
    }

    // Per-core physical micro-meter grid (0..physical_count), btop/htop style!
    let mem_rows = 3usize;
    let grid_rows = inner_h.saturating_sub(1 + mem_rows);
    let phys = cpu.physical_count.min(48);
    if grid_rows > 0 && phys > 0 {
        let cols = if inner_w >= 88 {
            6
        } else if inner_w >= 64 {
            4
        } else {
            3
        };
        let cell_w = inner_w / cols;
        let bar_w = cell_w.saturating_sub(10).clamp(3, 10);
        let rows_needed = phys.div_ceil(cols).min(grid_rows);
        for r in 0..rows_needed {
            let mut line = String::with_capacity(inner_w * 2);
            for c in 0..cols {
                let cid = c * rows_needed + r;
                if cid >= phys {
                    continue;
                }
                let pct = cpu
                    .per_core_pct
                    .get(cid)
                    .map(|&(_, p)| p)
                    .unwrap_or(0.0);
                let tag = if cid == 0 {
                    format!("{}I0{}", th.ok(), th.text())
                } else if matches!(cid, 2 | 4 | 26 | 28) {
                    format!("{}D{:01}{}", th.accent(), cid % 10, th.text())
                } else {
                    format!("{}{:02}{}", th.dim(), cid, th.text())
                };
                let (bf, bt) = render_bar_parts(pct / 100.0, bar_w);
                let col = th.load_color(pct);
                line.push_str(&format!(
                    " {} {}{}{}{}{} {:3.0}%",
                    tag,
                    col,
                    bf,
                    th.track(),
                    bt,
                    th.text(),
                    pct
                ));
            }
            rows.push(line);
        }
    }

    // Memory & Engram section at bottom of CPU panel
    let used_gib = (mem.total_gib - mem.avail_gib).max(0.0);
    let used_frac = if mem.total_gib > 0.1 {
        used_gib / mem.total_gib
    } else {
        0.0
    };
    let mbar_w = inner_w.saturating_sub(36).clamp(6, 42);
    let (mbf, mbt) = render_bar_parts(used_frac, mbar_w);
    rows.push(format!(
        " {}RAM   {} {}{}{}{}{} {:5.1}/{:5.1} GiB ({:4.1}%)",
        th.dim(),
        th.text(),
        th.accent(),
        mbf,
        th.track(),
        mbt,
        th.text(),
        used_gib,
        mem.total_gib,
        used_frac * 100.0
    ));
    let ds4 = is_ds4_view(st);
    if ds4 {
        let eng_frac = if mem.total_gib > 0.1 {
            st.metrics.engram_ram_gib / mem.total_gib
        } else {
            0.0
        };
        let (ebf, ebt) = render_bar_parts(eng_frac, mbar_w);
        rows.push(format!(
            " {}Engram{} {}{}{}{}{} {:5.1} GiB pinned · avail {:5.1} GiB",
            th.dim(),
            th.text(),
            th.ok(),
            ebf,
            th.track(),
            ebt,
            th.text(),
            st.metrics.engram_ram_gib,
            mem.avail_gib,
        ));
    } else if st.state == MonitorState::Online {
        if inner_w >= 76 {
            rows.push(format!(
                " {}Cache {} prefix_hits={} · cached_tokens={} · tool_calls={} · avail {:5.1} GiB",
                th.dim(),
                th.text(),
                st.metrics.prefix_cache_hits,
                fmt_commas(st.metrics.cached_tokens_total),
                st.metrics.tool_calls_total,
                mem.avail_gib,
            ));
        } else {
            rows.push(format!(
                " {}Cache {} hit={} · tok={} · tools={} · av {:.1}G",
                th.dim(),
                th.text(),
                st.metrics.prefix_cache_hits,
                fmt_commas(st.metrics.cached_tokens_total),
                st.metrics.tool_calls_total,
                mem.avail_gib,
            ));
        }
    } else {
        rows.push(format!(
            " {}Avail {} {:5.1} GiB free · {:5.1} GiB page cache",
            th.dim(),
            th.text(),
            mem.avail_gib,
            mem.cached_gib,
        ));
    }
    if inner_w >= 62 {
        rows.push(format!(
            " {}Proc  {} rss={:.1} GiB · cache={:.1} GiB · swap={:.2}/{:.2} GiB",
            th.dim(),
            th.text(),
            st.proc_proof.rss_gib,
            mem.cached_gib,
            mem.swap_used_gib,
            mem.swap_total_gib,
        ));
    } else {
        rows.push(format!(
            " {}Proc{} rss={:.1}G · cache={:.1}G · swp={:.1}/{:.1}G",
            th.dim(),
            th.text(),
            st.proc_proof.rss_gib,
            mem.cached_gib,
            mem.swap_used_gib,
            mem.swap_total_gib,
        ));
    }

    let cpu_title = if ds4 && cpu.physical_count >= 40 {
        "CPU · 43+1 Core Isolation & Memory"
    } else {
        "CPU & Memory"
    };
    box_panel(cpu_title, &hdr_right, &rows, w, h, th)
}

fn render_ctx_expert_panel(st: &FrameState<'_>, w: usize, h: usize) -> Vec<String> {
    if !is_ds4_view(st) {
        return render_unified_telemetry_panel(st, w, h);
    }
    let th = st.theme;
    let inner_w = w.saturating_sub(2);
    let inner_h = h.saturating_sub(2);
    let m = st.metrics;
    let max_ctx_cap = m.max_context.max(st.health.max_context).max(1_048_576);

    let max_slot = m.slot_positions.iter().copied().max().unwrap_or(0);
    let hdr_right = format!(
        "max {:.1}K / {}K · hit {:.1}%",
        max_slot as f64 / 1000.0,
        max_ctx_cap / 1000,
        m.gpu_hit_rate * 100.0
    );

    let mut rows = Vec::with_capacity(inner_h);
    let sbar_w = inner_w.saturating_sub(34).clamp(12, 44);
    for si in 0..4 {
        let pos = m.slot_positions.get(si).copied().unwrap_or(0);
        let frac = pos as f64 / max_ctx_cap as f64;
        let col = if pos >= 100_000 {
            th.ok()
        } else if pos > 0 {
            th.accent()
        } else {
            th.dim()
        };
        let (sbf, sbt) = render_bar_parts(frac, sbar_w);
        rows.push(format!(
            " slot {} {}{}{}{}{} {:>9} ({:4.1}%)",
            si,
            col,
            sbf,
            th.track(),
            sbt,
            th.text(),
            fmt_commas(pos),
            frac * 100.0,
        ));
    }

    // Expert pool summary
    let hit_pct = m.gpu_hit_rate * 100.0;
    let lru_frac = m.lru_resident as f64 / m.lru_capacity.max(1) as f64;
    rows.push(format!(
        " {}Expert Pool{} hit={}{:5.2}%{} (pk {:5.2}%)  cold/L={}{:4.2}{} (min {:4.2})",
        th.dim(),
        th.text(),
        if hit_pct >= 86.0 { th.ok() } else { th.warn() },
        hit_pct,
        th.text(),
        st.hist.peak_hit_pct,
        if m.avg_cold_experts_per_layer <= 11.0 {
            th.ok()
        } else {
            th.warn()
        },
        m.avg_cold_experts_per_layer,
        th.text(),
        if st.hist.min_cold < 900.0 {
            st.hist.min_cold
        } else {
            m.avg_cold_experts_per_layer
        },
    ));
    let lbar_w = inner_w.saturating_sub(48).clamp(8, 28);
    let (lbf, lbt) = render_bar_parts(lru_frac, lbar_w);
    rows.push(format!(
        " {}LRU{} {}{}{}{}{} {}/{} ({:.1}%)  {}sys_pfx{} {}  {}cb{} {}",
        th.dim(),
        th.text(),
        th.ok(),
        lbf,
        th.track(),
        lbt,
        th.text(),
        m.lru_resident,
        m.lru_capacity,
        lru_frac * 100.0,
        th.dim(),
        th.text(),
        m.sys_prefix_hits,
        th.dim(),
        th.text(),
        m.cont_batch_steps,
    ));

    // Remaining rows: Braille waveform of GPU Expert Hit % (50..100%)
    let gh = inner_h.saturating_sub(rows.len());
    if gh >= 2 && inner_w > 12 {
        let gw = inner_w.saturating_sub(7);
        let vals: Vec<f64> = st.hist.hit_pct.iter().copied().collect();
        let graph = render_braille_graph(&vals, gw, gh, 50.0, 100.0);
        for (ri, gline) in graph.into_iter().enumerate() {
            let label = if ri == 0 {
                "100%┤"
            } else if ri + 1 == gh {
                " 50%┤"
            } else {
                "    │"
            };
            rows.push(format!(" {}{}{}{}{}", th.dim(), label, th.ok(), gline, th.text()));
        }
    }

    let ctx_label = if max_ctx_cap >= 1_048_576 {
        let m_val = (max_ctx_cap as f64) / 1_048_576.0;
        if (m_val - m_val.round()).abs() < 0.05 {
            format!("{}M", m_val.round() as u64)
        } else {
            format!("{:.1}M", m_val)
        }
    } else {
        format!("{}K", max_ctx_cap / 1024)
    };
    let kv_fmt = m.kv_format.trim().to_ascii_lowercase();
    let kv_label = match kv_fmt.as_str() {
        "turboquant" | "tq" => "TQ KV",
        "int8" => "INT8 KV",
        "fp16" => "FP16 KV",
        "fp4" => "FP4 KV",
        "" => "KV",
        other => other,
    };
    let title = format!("Context Slots ({ctx_label} {kv_label}) & Expert Cache");
    box_panel(&title, &hdr_right, &rows, w, h, th)
}

fn render_unified_telemetry_panel(st: &FrameState<'_>, w: usize, h: usize) -> Vec<String> {
    let th = st.theme;
    let inner_w = w.saturating_sub(2);
    let inner_h = h.saturating_sub(2);
    let m = st.metrics;
    let max_ctx_cap = m.max_context.max(st.health.max_context);
    let ctx_label = if max_ctx_cap >= 1_048_576 {
        format!("{:.1}M", max_ctx_cap as f64 / 1_048_576.0)
    } else if max_ctx_cap > 0 {
        format!("{}K", max_ctx_cap / 1024)
    } else {
        "-".to_string()
    };
    let kv_mode = if !m.kv_mode.is_empty() {
        m.kv_mode.as_str()
    } else if !st.health.kv_mode.is_empty() {
        st.health.kv_mode.as_str()
    } else {
        "auto"
    };
    let tp = if m.tp > 0 { m.tp } else { st.health.tp };
    let port_lbl = endpoint_port_label(st.endpoint);
    let mut rows = Vec::with_capacity(inner_h);

    if st.state == MonitorState::Booting {
        let pid = st.proc_proof.pid.unwrap_or(0);
        let cm_col = if st.proc_proof.cuda_maps == 0 { th.ok() } else { th.hot() };
        rows.push(format!(
            " {}mode{}      {}BOOTING{} (loading weights…)",
            th.dim(),
            th.text(),
            th.warn(),
            th.text()
        ));
        rows.push(format!(
            " {}model{}     {}",
            th.dim(),
            th.text(),
            resolved_model_name(st)
        ));
        rows.push(format!(
            " {}pid{}       {} ({})  {}│{}  {}gpus{} {}",
            th.dim(),
            th.text(),
            pid,
            if st.proc_proof.comm.is_empty() { "dyalith" } else { &st.proc_proof.comm },
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            st.proc_proof.gpus_hint.as_deref().unwrap_or("auto"),
        ));
        rows.push(format!(
            " {}zero_cuda{} {}cuda_maps={} nv_fds={} rss={:.2} GiB{}",
            th.dim(),
            th.text(),
            cm_col,
            st.proc_proof.cuda_maps,
            st.proc_proof.nvidia_fds,
            st.proc_proof.rss_gib,
            th.text(),
        ));
        if let Some(ph) = st.proc_proof.port_hint {
            rows.push(format!(
                " {}port_hint{} :{ph} (waiting for TCP bind)",
                th.dim(),
                th.text(),
            ));
        } else {
            rows.push(format!(
                " {}status{}    waiting for TCP bind / /health ready",
                th.dim(),
                th.text(),
            ));
        }
        return box_panel("Server Boot Telemetry", &format!("pid={pid}"), &rows, w, h, th);
    }

    if st.state == MonitorState::CliActive {
        let pid = st.proc_proof.pid.unwrap_or(0);
        let cm_col = if st.proc_proof.cuda_maps == 0 { th.ok() } else { th.hot() };
        rows.push(format!(
            " {}mode{}      {}CLI ACTIVE{}  (one-shot / benchmark)",
            th.dim(),
            th.text(),
            th.ok(),
            th.text()
        ));
        rows.push(format!(
            " {}model{}     {}",
            th.dim(),
            th.text(),
            resolved_model_name(st)
        ));
        rows.push(format!(
            " {}pid{}       {} ({})  {}│{}  {}gpus{} {}",
            th.dim(),
            th.text(),
            pid,
            if st.proc_proof.comm.is_empty() { "dyalith" } else { &st.proc_proof.comm },
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            st.proc_proof.gpus_hint.as_deref().unwrap_or("auto"),
        ));
        rows.push(format!(
            " {}zero_cuda{} {}cuda_maps={} nv_fds={} rss={:.2} GiB{}",
            th.dim(),
            th.text(),
            cm_col,
            st.proc_proof.cuda_maps,
            st.proc_proof.nvidia_fds,
            st.proc_proof.rss_gib,
            th.text(),
        ));
        rows.push(format!(
            " {}status{}    live GPU + CPU telemetry active",
            th.dim(),
            th.text()
        ));
        let cli_title = if inner_w < 54 {
            "CLI Run Telemetry"
        } else {
            "CLI Run Telemetry (Auto-Discovered)"
        };
        return box_panel(cli_title, &format!("pid={pid}"), &rows, w, h, th);
    }

    if st.state == MonitorState::Idle {
        if st.explicit_url && st.err.is_some() {
            rows.push(format!(
                " {}mode{}      {}OFFLINE{} (explicit --url unreachable)",
                th.dim(),
                th.text(),
                th.warn(),
                th.text()
            ));
            rows.push(format!(
                " {}endpoint{}  {}",
                th.dim(),
                th.text(),
                st.endpoint
            ));
        } else {
            rows.push(format!(
                " {}mode{}      {}IDLE{} (no dyalith process)",
                th.dim(),
                th.text(),
                th.dim(),
                th.text()
            ));
            rows.push(format!(
                " {}scan{}      /proc/*/fd + /proc/net/tcp[6]",
                th.dim(),
                th.text()
            ));
        }
        if st.gpu_apps.is_empty() {
            rows.push(format!(
                " {}gpu_apps{}  none (GPUs free)",
                th.dim(),
                th.text()
            ));
        } else {
            for app in st.gpu_apps.iter().take(inner_h.saturating_sub(rows.len())) {
                rows.push(format!(
                    " {}GPU busy:{} {}",
                    th.warn(),
                    th.text(),
                    fmt_gpu_app(app)
                ));
            }
        }
        let hdr = if st.gpu_apps.is_empty() { "idle" } else { "gpu busy" };
        return box_panel("Runtime Status", hdr, &rows, w, h, th);
    }

    let dec_disp = if st.live_tok_s >= 1.5 {
        st.live_tok_s
    } else {
        m.last_decode_tok_s
    };
    let pf_disp = if st.live_prefill_tok_s >= 5.0 {
        st.live_prefill_tok_s
    } else {
        m.last_prefill_tok_s
    };
    let zero_cuda = m.zero_cuda || st.health.zero_cuda;
    let eng = effective_engine(st);
    let arch = if !m.arch.is_empty() {
        m.arch.as_str()
    } else if !st.health.arch.is_empty() {
        st.health.arch.as_str()
    } else {
        "-"
    };

    rows.push(format!(
        " {}decode tok/s{}  {}{:6.2}{}   {}prefill tok/s{}  {}{:7.1}{}",
        th.dim(),
        th.text(),
        th.ok(),
        dec_disp,
        th.text(),
        th.dim(),
        th.text(),
        th.accent(),
        pf_disp,
        th.text(),
    ));
    rows.push(format!(
        " {}requests{}      {} (active={})   {}tool_calls{}  {}",
        th.dim(),
        th.text(),
        m.total_requests,
        m.active_requests,
        th.dim(),
        th.text(),
        m.tool_calls_total,
    ));
    rows.push(format!(
        " {}prefix_cache{}  hits={}   {}cached_tokens{}  {}",
        th.dim(),
        th.text(),
        m.prefix_cache_hits,
        th.dim(),
        th.text(),
        fmt_commas(m.cached_tokens_total),
    ));
    rows.push(format!(
        " {}last_tokens{}   prompt={} · gen={} · total_gen={}",
        th.dim(),
        th.text(),
        fmt_commas(m.last_prompt_tokens),
        fmt_commas(m.last_completion_tokens),
        fmt_commas(m.total_tokens_generated),
    ));
    rows.push(format!(
        " {}context/kv{}    max_seq={} ({}) · kv_mode={} · zero_cuda={}{}{}",
        th.dim(),
        th.text(),
        fmt_commas(max_ctx_cap),
        ctx_label,
        kv_mode,
        if zero_cuda { th.ok() } else { th.dim() },
        zero_cuda,
        th.text(),
    ));
    rows.push(format!(
        " {}engine/arch{}   {} · {} · TP={} · {}",
        th.dim(),
        th.text(),
        if eng.is_empty() { "-" } else { eng },
        arch,
        tp,
        port_lbl,
    ));

    let gh = inner_h.saturating_sub(rows.len());
    if gh >= 2 && inner_w > 12 {
        let gw = inner_w.saturating_sub(7);
        let vals: Vec<f64> = st.hist.tok_s.iter().copied().collect();
        let ymax = vals.iter().copied().fold(40.0_f64, f64::max).max(40.0);
        let ceil = ((ymax / 20.0).ceil() * 20.0).min(200.0);
        let graph = render_braille_graph(&vals, gw, gh, 0.0, ceil);
        for (ri, gline) in graph.into_iter().enumerate() {
            let label = if ri == 0 {
                format!("{:4.0}┤", ceil)
            } else if ri + 1 == gh {
                "   0┤".to_string()
            } else {
                "    │".to_string()
            };
            rows.push(format!(" {}{}{}{}{}", th.dim(), label, th.accent(), gline, th.text()));
        }
    }

    let title = format!("Model Telemetry ({ctx_label} {kv_mode})");
    let hdr_right = format!("TP={tp} · {port_lbl}");
    box_panel(&title, &hdr_right, &rows, w, h, th)
}

fn format_effort_badge(effort: &str, budget: u64) -> String {
    let e = effort.trim();
    if e.is_empty() {
        return "-".to_string();
    }
    if e.eq_ignore_ascii_case("none") {
        return "none".to_string();
    }
    let short = match e {
        "medium" => "med",
        other => other,
    };
    if budget > 0 {
        if short.chars().all(|c| c.is_ascii_digit()) {
            format!("{budget}/100")
        } else {
            format!("{short}({budget})")
        }
    } else {
        short.to_string()
    }
}

fn render_requests_panel(st: &FrameState<'_>, w: usize, h: usize) -> Vec<String> {
    let th = st.theme;
    let inner_w = w.saturating_sub(2);
    let inner_h = h.saturating_sub(2);
    if !is_ds4_view(st) {
        let mut rows = Vec::with_capacity(inner_h);
        match st.state {
            MonitorState::Booting => {
                let pid = st.proc_proof.pid.unwrap_or(0);
                let cm_col = if st.proc_proof.cuda_maps == 0 { th.ok() } else { th.hot() };
                rows.push(format!(
                    " {}booting{} {} (pid={pid})  {}│{}  loading weights into VRAM/RAM before binding HTTP",
                    th.warn(),
                    th.text(),
                    resolved_model_name(st),
                    th.dim(),
                    th.text(),
                ));
                rows.push(format!(
                    " {}proof{}   {}cuda_maps={}{} · nv_fds={} · rss={:.2} GiB · port_hint={}",
                    th.dim(),
                    th.text(),
                    cm_col,
                    st.proc_proof.cuda_maps,
                    th.text(),
                    st.proc_proof.nvidia_fds,
                    st.proc_proof.rss_gib,
                    st.proc_proof
                        .port_hint
                        .map(|p| format!(":{p}"))
                        .unwrap_or_else(|| "-".to_string()),
                ));
                return box_panel("Boot Status (Auto-Discovered)", "booting", &rows, w, h, th);
            }
            MonitorState::CliActive => {
                let pid = st.proc_proof.pid.unwrap_or(0);
                let cm_col = if st.proc_proof.cuda_maps == 0 { th.ok() } else { th.hot() };
                rows.push(format!(
                    " {}cli active{} running benchmark/one-shot: {}{}{} (pid={pid})",
                    th.ok(),
                    th.text(),
                    th.accent(),
                    resolved_model_name(st),
                    th.text(),
                ));
                rows.push(format!(
                    " {}proof{}      {}cuda_maps={}{} · nv_fds={} · rss={:.2} GiB · gpus={}",
                    th.dim(),
                    th.text(),
                    cm_col,
                    st.proc_proof.cuda_maps,
                    th.text(),
                    st.proc_proof.nvidia_fds,
                    st.proc_proof.rss_gib,
                    st.proc_proof.gpus_hint.as_deref().unwrap_or("auto"),
                ));
                return box_panel("CLI Run Status (Auto-Discovered)", "cli active", &rows, w, h, th);
            }
            MonitorState::Idle => {
                if st.explicit_url && st.err.is_some() {
                    rows.push(format!(
                        " {}endpoint{} {} unreachable ({})",
                        th.warn(),
                        th.text(),
                        st.endpoint,
                        st.err.unwrap_or("")
                    ));
                    return box_panel("Endpoint Status", "offline", &rows, w, h, th);
                }
                rows.push(format!(
                    " {}auto-discovery{} idle — no local dyalith process found (scanning /proc/*/fd + /proc/net/tcp[6])",
                    th.dim(),
                    th.text()
                ));
                if st.gpu_apps.is_empty() {
                    rows.push(format!(
                        " {}gpu_apps{}       no non-dyalith compute processes reported by nvidia-smi",
                        th.dim(),
                        th.text()
                    ));
                } else {
                    for app in st.gpu_apps.iter().take(inner_h.saturating_sub(rows.len())) {
                        rows.push(format!(
                            " {}GPU busy:{}      {}",
                            th.warn(),
                            th.text(),
                            fmt_gpu_app(app)
                        ));
                    }
                }
                return box_panel("Auto-Discovery Status", "idle", &rows, w, h, th);
            }
            MonitorState::Online => {
                if let Some(e) = st.err {
                    rows.push(format!(
                        " {}endpoint{} {}  {}│{}  {}err{} {}{}{}",
                        th.dim(),
                        th.text(),
                        st.endpoint,
                        th.dim(),
                        th.text(),
                        th.hot(),
                        th.text(),
                        th.hot(),
                        e,
                        th.text(),
                    ));
                    return box_panel("Session Summary (/api/metrics)", "error", &rows, w, h, th);
                }
            }
        }
        let m = st.metrics;
        let dec_disp = if st.live_tok_s >= 1.5 { st.live_tok_s } else { m.last_decode_tok_s };
        let pf_disp = if st.live_prefill_tok_s >= 5.0 { st.live_prefill_tok_s } else { m.last_prefill_tok_s };
        rows.push(format!(
            " {}endpoint{} {}  {}│{}  {}engine{} {}  {}│{}  {}model{} {}",
            th.dim(),
            th.text(),
            st.endpoint,
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            effective_engine(st),
            th.dim(),
            th.text(),
            th.dim(),
            th.text(),
            resolved_model_name(st),
        ));
        if inner_w >= 136 {
            rows.push(format!(
                " {}decode{} {:5.1} t/s  {}│{}  {}prefill{} {:6.0} t/s  {}│{}  {}requests{} {}  {}│{}  {}total_tokens_generated{} {}  {}│{}  {}tool_calls{} {}  {}│{}  {}prefix_cache_hits{} {} ({} cached)",
                th.dim(),
                th.text(),
                dec_disp,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                pf_disp,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                m.total_requests,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                fmt_commas(m.total_tokens_generated),
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                m.tool_calls_total,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                m.prefix_cache_hits,
                fmt_commas(m.cached_tokens_total),
            ));
        } else {
            rows.push(format!(
                " {}decode{} {:5.1} t/s  {}│{}  {}prefill{} {:6.0} t/s  {}│{}  {}requests{} {}",
                th.dim(),
                th.text(),
                dec_disp,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                pf_disp,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                m.total_requests,
            ));
            rows.push(format!(
                " {}total_tokens_generated{} {}  {}│{}  {}tool_calls{} {}  {}│{}  {}prefix_cache_hits{} {} ({} cached)",
                th.dim(),
                th.text(),
                fmt_commas(m.total_tokens_generated),
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                m.tool_calls_total,
                th.dim(),
                th.text(),
                th.dim(),
                th.text(),
                m.prefix_cache_hits,
                fmt_commas(m.cached_tokens_total),
            ));
        }
        let hdr_right = format!(
            "ready={} · requests={} · tool_calls={} · zero_cuda={}",
            m.engine_ready || st.health.engine_ready,
            m.total_requests,
            m.tool_calls_total,
            m.zero_cuda || st.health.zero_cuda,
        );
        return box_panel("Session Summary (/api/metrics)", &hdr_right, &rows, w, h, th);
    }
    let live_eff = format_effort_badge(&st.metrics.last_reasoning_effort, st.metrics.last_reasoning_budget);
    let hdr_right = if live_eff == "-" {
        format!(
            "total={} · aborted={} · loop_guard={}",
            st.metrics.total_requests,
            st.metrics.aborted_requests,
            st.metrics.total_loop_guard_triggers
        )
    } else {
        format!(
            "effort={} · total={} · aborted={} · loop_guard={}",
            live_eff,
            st.metrics.total_requests,
            st.metrics.aborted_requests,
            st.metrics.total_loop_guard_triggers
        )
    };

    let wide = w >= 145;
    let mut rows = Vec::with_capacity(inner_h);
    if wide {
        rows.push(format!(
            " {}{:>5} {:>4} {:>9} {:>6} {:>7} {:>8} {:>7} {:>5} {:>5} {:>9} {:<8} {:>6} {:>8} {:>6} {:>5} {:>4} {:>4} {:>8} {:<6}{}",
            th.dim(),
            "REQ",
            "SLOT",
            "CTX_POS",
            "REUSE",
            "PREFILL",
            "PF_T/S",
            "TTFT",
            "GEN",
            "THINK",
            "DECODE",
            "SPEED",
            "ACCEPT",
            "SUF/CPY",
            "HIT%",
            "COLD",
            "TEMP",
            "MODE",
            "EFFORT",
            "STATUS",
            th.text(),
        ));
    } else {
        rows.push(format!(
            " {}{:>5} {:>4} {:>9} {:>6} {:>7} {:>7} {:>5} {:>5} {:>9} {:>6} {:>6} {:>5} {:>8} {:<6}{}",
            th.dim(),
            "REQ",
            "SLOT",
            "CTX_POS",
            "REUSE",
            "PREFILL",
            "TTFT",
            "GEN",
            "THINK",
            "DECODE",
            "ACCEPT",
            "HIT%",
            "COLD",
            "EFFORT",
            "STATUS",
            th.text(),
        ));
    }

    let max_rows = inner_h.saturating_sub(1);
    let take_start = st.reqs.len().saturating_sub(max_rows);
    for (idx, r) in st.reqs[take_start..].iter().rev().enumerate() {
        let reuse_pct = if r.prompt_tokens > 0 {
            100.0 * (r.prefix_reuse as f64) / (r.prompt_tokens as f64)
        } else {
            0.0
        };
        let dcol = if r.decode_tok_s >= 50.0 {
            th.ok()
        } else if r.decode_tok_s >= 38.0 {
            th.accent()
        } else {
            th.text()
        };
        let hcol = if r.gpu_hit >= 0.88 {
            th.ok()
        } else if r.gpu_hit >= 0.78 {
            th.text()
        } else {
            th.dim()
        };
        let eff_str = format_effort_badge(&r.reasoning_effort, r.reasoning_budget);
        let ecol = match r.reasoning_effort.as_str() {
            "" | "none" => th.dim(),
            "low" => th.ok(),
            "max" => th.warn(),
            _ => th.accent(),
        };
        let scol = if r.status == "stop" || r.status == "length" {
            th.ok()
        } else {
            th.warn()
        };
        let bold = if idx == 0 { "\x1b[1m" } else { "" };
        if wide {
            let (dbf, dbt) = render_bar_parts(r.decode_tok_s / 100.0, 8);
            let mode = if r.coupled { "CPLD" } else { "GRDY" };
            rows.push(format!(
                " {}{:>5} {:>4} {:>9} {:5.1}% {:>7} {:>6.0}/s {:>5.0}ms {:>5} {:>5} {}{:5.1} t/s{} {}{}{}{}{} {:5.2}x {:>3}/{:<4} {}{:5.1}%{} {:5.2} {:4.2} {:>4} {}{:>8}{} {}{:<6}{}",
                bold,
                format!("#{}", r.req_id),
                r.slot,
                fmt_commas(r.ctx_pos),
                reuse_pct,
                r.prefill_tok,
                r.prefill_tok_s,
                r.ttft_ms,
                r.gen_tok,
                r.think_tok,
                dcol,
                r.decode_tok_s,
                th.text(),
                dcol,
                dbf,
                th.track(),
                dbt,
                th.text(),
                r.dspark_accept,
                r.suffix_hits,
                r.copy_draft_tok,
                hcol,
                r.gpu_hit * 100.0,
                th.text(),
                r.cold_per_l,
                r.temp,
                mode,
                ecol,
                truncate_chars(&eff_str, 8),
                th.text(),
                scol,
                truncate_chars(&r.status, 6),
                "\x1b[0m",
            ));
        } else {
            rows.push(format!(
                " {}{:>5} {:>4} {:>9} {:5.1}% {:>7} {:>5.0}ms {:>5} {:>5} {}{:5.1} t/s{} {:5.2}x {}{:5.1}%{} {:5.2} {}{:>8}{} {}{:<6}{}",
                bold,
                format!("#{}", r.req_id),
                r.slot,
                fmt_commas(r.ctx_pos),
                reuse_pct,
                r.prefill_tok,
                r.ttft_ms,
                r.gen_tok,
                r.think_tok,
                dcol,
                r.decode_tok_s,
                th.text(),
                r.dspark_accept,
                hcol,
                r.gpu_hit * 100.0,
                th.text(),
                r.cold_per_l,
                ecol,
                truncate_chars(&eff_str, 8),
                th.text(),
                scol,
                truncate_chars(&r.status, 6),
                "\x1b[0m",
            ));
        }
    }

    box_panel("Recent Requests (/api/recent_requests)", &hdr_right, &rows, w, h, th)
}

fn box_panel(
    title: &str,
    right_label: &str,
    body: &[String],
    w: usize,
    h: usize,
    th: Theme,
) -> Vec<String> {
    let mut out = Vec::with_capacity(h);
    let inner_w = w.saturating_sub(2);
    let inner_h = h.saturating_sub(2);

    // Top border: ╭─ Title ────────── right ─╮ (exact inner_w visible chars between ╭ and ╮)
    let title_fit = truncate_chars(title, inner_w.saturating_sub(4));
    let left_vis = 2 + title_fit.chars().count() + 1; // "─ " + title + " "
    let right_fit = if right_label.is_empty() || inner_w <= left_vis + 4 {
        String::new()
    } else {
        truncate_chars(right_label, inner_w.saturating_sub(left_vis + 4))
    };
    let right_vis = if right_fit.is_empty() {
        0
    } else {
        1 + right_fit.chars().count() + 2 // " " + right + " ─"
    };
    let fill = inner_w.saturating_sub(left_vis + right_vis);
    if right_fit.is_empty() {
        out.push(format!(
            "{}╭─ {}{}{} {}╮\x1b[0m",
            th.border(),
            th.title(),
            title_fit,
            th.border(),
            "─".repeat(fill),
        ));
    } else {
        out.push(format!(
            "{}╭─ {}{}{} {}{} {} {}─╮\x1b[0m",
            th.border(),
            th.title(),
            title_fit,
            th.border(),
            "─".repeat(fill),
            th.dim(),
            right_fit,
            th.border(),
        ));
    }

    // Body rows padded/clipped to exact inner_w visible columns.
    for r in 0..inner_h {
        let content = body.get(r).map(String::as_str).unwrap_or("");
        let fitted = fit_ansi_width(content, inner_w);
        out.push(format!(
            "{}│{}{}{}│\x1b[0m",
            th.border(),
            th.text(),
            fitted,
            th.border(),
        ));
    }

    // Bottom border
    out.push(format!(
        "{}╰{}╯\x1b[0m",
        th.border(),
        "─".repeat(inner_w),
    ));
    out
}

fn shorten_gpu_name(name: &str) -> String {
    if name.contains("PG500") {
        "PG500".to_string()
    } else if name.contains("V100S") {
        "V100S".to_string()
    } else if name.contains("V100") {
        "V100".to_string()
    } else {
        truncate_chars(name.trim_start_matches("Tesla ").trim_start_matches("NVIDIA "), 6)
    }
}

fn fmt_uptime(sec: f64) -> String {
    let s = sec.max(0.0) as u64;
    let h = s / 3600;
    let m = (s % 3600) / 60;
    let r = s % 60;
    format!("{h}h{m:02}m{r:02}s")
}

fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn truncate_chars(s: &str, max_c: usize) -> String {
    s.chars().take(max_c).collect()
}

/// Compute visible column width ignoring ANSI CSI escape sequences.
pub fn vis_len(s: &str) -> usize {
    let mut count = 0usize;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.next() == Some('[') {
                for cc in chars.by_ref() {
                    if ('@'..='~').contains(&cc) {
                        break;
                    }
                }
            }
        } else {
            count += 1;
        }
    }
    count
}

/// Clip or right-pad an ANSI-styled string to exact visible column width `target`.
pub fn fit_ansi_width(s: &str, target: usize) -> String {
    let mut out = String::with_capacity(s.len() + target);
    let mut vis = 0usize;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            out.push(c);
            if let Some(n) = chars.next() {
                out.push(n);
                if n == '[' {
                    for cc in chars.by_ref() {
                        out.push(cc);
                        if ('@'..='~').contains(&cc) {
                            break;
                        }
                    }
                }
            }
        } else if vis < target {
            out.push(c);
            vis += 1;
        }
    }
    if vis < target {
        for _ in vis..target {
            out.push(' ');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::RunMode;

    fn strip_ansi(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut chars = s.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                if chars.next() == Some('[') {
                    for cc in chars.by_ref() {
                        if ('@'..='~').contains(&cc) {
                            break;
                        }
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    fn assert_frame_geometry(frame: &str, w: usize, h: usize, label: &str) {
        let clean = strip_ansi(frame);
        let lines: Vec<&str> = clean.split("\r\n").collect();
        assert_eq!(lines.len(), h, "{label} {w}x{h}: unexpected line count");
        for (idx, line) in lines.iter().enumerate() {
            let cols = line.chars().count();
            assert!(
                cols <= w,
                "{label} {w}x{h} row {idx}: overflow ({cols} > {w}): {line:?}"
            );
            assert_eq!(
                cols, w,
                "{label} {w}x{h} row {idx}: width mismatch ({cols} != {w}): {line:?}"
            );
            assert!(
                !line.contains("00s500ms"),
                "{label} {w}x{h} row {idx}: smashed uptime+interval: {line:?}"
            );
            if idx > 0 {
                let first = line.chars().next().unwrap_or(' ');
                let last = line.chars().last().unwrap_or(' ');
                assert!(
                    matches!(first, '╭' | '│' | '╰'),
                    "{label} {w}x{h} row {idx}: bad left border {first:?}: {line:?}"
                );
                assert!(
                    matches!(last, '╮' | '│' | '╯'),
                    "{label} {w}x{h} row {idx}: bad right border {last:?}: {line:?}"
                );
            }
        }
    }

    #[test]
    fn test_vis_len_and_fit_width() {
        let s = "\x1b[38;5;71mhello\x1b[0m world";
        assert_eq!(vis_len(s), 11);
        let clipped = fit_ansi_width(s, 7);
        assert_eq!(vis_len(&clipped), 7);
        let padded = fit_ansi_width(s, 15);
        assert_eq!(vis_len(&padded), 15);
    }

    #[test]
    fn test_render_frame_headless_no_panic() {
        let health = HealthSnapshot {
            model: "DeepSeek-V4.1-Flash-1214".into(),
            zero_cuda: true,
            max_context: 1_048_576,
            ..Default::default()
        };
        let metrics = MetricsSnapshot {
            uptime_sec: 3661.0,
            active_requests: 1,
            active_batch_size: 1,
            total_requests: 170,
            total_tokens_generated: 115_948,
            last_decode_tok_s: 53.2,
            last_reasoning_effort: "low".to_string(),
            last_reasoning_budget: 50,
            gpu_hit_rate: 0.888,
            avg_cold_experts_per_layer: 9.8,
            lru_resident: 6290,
            lru_capacity: 6332,
            slot_positions: vec![920, 843, 1494, 589_822],
            engram_ram_gib: 189.17,
            ..Default::default()
        };
        let reqs = vec![RecentRequest {
            req_id: 91,
            slot: 2,
            ctx_pos: 175_200,
            prompt_tokens: 174_566,
            prefix_reuse: 174_000,
            prefill_tok: 566,
            prefill_tok_s: 180.0,
            ttft_ms: 3144.0,
            gen_tok: 634,
            think_tok: 215,
            decode_tok_s: 49.8,
            dspark_accept: 3.40,
            suffix_hits: 22,
            copy_draft_tok: 140,
            coupled: true,
            reasoning_effort: "low".to_string(),
            reasoning_budget: 50,
            gpu_hit: 0.885,
            cold_per_l: 9.80,
            temp: 1.0,
            status: "stop".to_string(),
        }];
        let mut hist = History::new(120);
        hist.push(53.2, 2950.0, &[], 88.8, 9.8, 98.0, &reqs);
        let frame = render_frame(&FrameState {
            width: 160,
            height: 44,
            theme: Theme::Classic,
            graph_mode: GraphMode::Auto,
            interval_ms: 500,
            state: MonitorState::Online,
            explicit_url: false,
            uptime_sec: 3661.0,
            endpoint: "http://127.0.0.1:8090",
            err: None,
            health: &health,
            metrics: &metrics,
            reqs: &reqs,
            gpus: &[],
            gpu_apps: &[],
            cpu: &CpuSnapshot::default(),
            mem: &MemInfo::default(),
            proc_proof: &ProcProof::default(),
            live_tok_s: 53.2,
            live_prefill_tok_s: 0.0,
            hist: &hist,
        });
        assert!(frame.contains("dyatop"));
        assert!(frame.contains("589,822"));
        assert!(frame.contains("effort=low(50)"));
        assert!(frame.contains("low(50)"));
        assert!(frame.contains("215"));
        let narrow_frame = render_frame(&FrameState {
            width: 120,
            height: 36,
            theme: Theme::Classic,
            graph_mode: GraphMode::Auto,
            interval_ms: 500,
            state: MonitorState::Online,
            explicit_url: false,
            uptime_sec: 3661.0,
            endpoint: "http://127.0.0.1:8090",
            err: None,
            health: &health,
            metrics: &metrics,
            reqs: &reqs,
            gpus: &[],
            gpu_apps: &[],
            cpu: &CpuSnapshot::default(),
            mem: &MemInfo::default(),
            proc_proof: &ProcProof::default(),
            live_tok_s: 53.2,
            live_prefill_tok_s: 0.0,
            hist: &hist,
        });
        assert!(narrow_frame.contains("low(50)"));
        assert!(narrow_frame.contains("215"));
        assert_eq!(format_effort_badge("none", 0), "none");
        assert_eq!(format_effort_badge("low", 50), "low(50)");
        assert_eq!(format_effort_badge("medium", 75), "med(75)");
        assert_eq!(format_effort_badge("high", 75), "high(75)");
        assert_eq!(format_effort_badge("max", 100), "max(100)");
        assert_eq!(format_effort_badge("63", 63), "63/100");
        assert_eq!(format_effort_badge("", 0), "-");
        assert_eq!(format_gpu_panel_title(&[]), "GPUs · 0 CUDA");
        let bw_gpu = vec![GpuStat {
            idx: 0,
            name: "NVIDIA GeForce RTX 5080".to_string(),
            util_pct: 82.0,
            mem_used_mib: 6120,
            mem_total_mib: 16303,
            temp_c: 36,
            power_w: 185.0,
            sm_mhz: 2730,
            ecc_uncorr: 0,
        }];
        assert_eq!(
            format_gpu_panel_title(&bw_gpu),
            "GPUs · 1× Blackwell RTX 5080 (0 CUDA)"
        );
        let v100s = vec![
            GpuStat {
                idx: 0,
                name: "Tesla V100-PCIE-32GB".to_string(),
                ..GpuStat::default()
            };
            4
        ];
        assert_eq!(format_gpu_panel_title(&v100s), "GPUs · 4× Volta PCIe (0 CUDA)");
        let mi350x = vec![GpuStat {
            idx: 0,
            name: "AMD Instinct MI350X".to_string(),
            ..GpuStat::default()
        }];
        assert_eq!(
            format_gpu_panel_title(&mi350x),
            "GPUs · 1× Instinct MI350X (0 ROCm)"
        );
        let radeon = vec![GpuStat {
            idx: 0,
            name: "AMD Radeon RX 9070 XT".to_string(),
            ..GpuStat::default()
        }];
        assert_eq!(
            format_gpu_panel_title(&radeon),
            "GPUs · 1× Radeon RX 9070 XT (0 ROCm)"
        );

        // Also test live prefill rendering path + dynamic 10M TurboQuant KV title
        let mut pf_metrics = metrics.clone();
        pf_metrics.active_prefill_done = 245_760;
        pf_metrics.active_prefill_total = 630_865;
        pf_metrics.active_prefill_tok_s = 3040.0;
        pf_metrics.kv_format = "turboquant".to_string();
        pf_metrics.max_context = 10_485_760;
        let pf_frame = render_frame(&FrameState {
            width: 180,
            height: 48,
            theme: Theme::Classic,
            graph_mode: GraphMode::Auto,
            interval_ms: 500,
            state: MonitorState::Online,
            explicit_url: false,
            uptime_sec: 3661.0,
            endpoint: "http://127.0.0.1:8090",
            err: None,
            health: &health,
            metrics: &pf_metrics,
            reqs: &[],
            gpus: &[],
            gpu_apps: &[],
            cpu: &CpuSnapshot::default(),
            mem: &MemInfo::default(),
            proc_proof: &ProcProof::default(),
            live_tok_s: 0.0,
            live_prefill_tok_s: 3040.0,
            hist: &hist,
        });
        assert!(pf_frame.contains("PREFILL"));
        assert!(pf_frame.contains("245,760"));
        assert!(pf_frame.contains("Context Slots (10M TQ KV) & Expert Cache"));

        // Booting state (dyalith --serve alive, no TCP socket bound yet)
        let boot_proc = ProcProof {
            pid: Some(753541),
            cuda_maps: 0,
            nvidia_fds: 7,
            rss_gib: 12.4,
            mode: RunMode::Server,
            model_hint: "DeepSeek-V4.1-Flash-1214".into(),
            ..Default::default()
        };
        let boot_frame = render_frame(&FrameState {
            width: 180,
            height: 44,
            theme: Theme::Classic,
            graph_mode: GraphMode::Auto,
            interval_ms: 500,
            state: MonitorState::Booting,
            explicit_url: false,
            uptime_sec: 14.0,
            endpoint: "",
            err: None,
            health: &HealthSnapshot::default(),
            metrics: &MetricsSnapshot::default(),
            reqs: &[],
            gpus: &[],
            gpu_apps: &[],
            cpu: &CpuSnapshot::default(),
            mem: &MemInfo::default(),
            proc_proof: &boot_proc,
            live_tok_s: 0.0,
            live_prefill_tok_s: 0.0,
            hist: &hist,
        });
        let boot_clean = strip_ansi(&boot_frame);
        assert!(boot_clean.contains("BOOTING (loading weights…)"));
        assert!(boot_clean.contains("pid=753541"));
        assert!(!boot_clean.contains("OFFLINE"));
        assert!(!boot_clean.contains(":8090"));
        assert!(!boot_clean.contains("ERR:"));
    }

    #[test]
    fn test_box_panel_exact_column_alignment() {
        let rows = vec![" hello world".to_string(), " 12345".to_string()];
        for w in [60usize, 89, 106, 115, 213] {
            let panel = box_panel("Inference · Decode tok/s", "live 53.2 tok/s · peak 93.7", &rows, w, 5, Theme::Classic);
            assert_eq!(panel.len(), 5);
            for (i, line) in panel.iter().enumerate() {
                assert_eq!(vis_len(line), w, "row {i} width mismatch for w={w}");
            }
        }
    }

    #[test]
    fn test_render_qwen35_discovered_on_8095() {
        let health = HealthSnapshot {
            engine: "dyalith-qwen35".into(),
            model: "Qwen3.8-27B-UD-IQ4_XS.gguf".into(),
            arch: "sm_70".into(),
            tp: 4,
            allreduce: "bar1_p2p".into(),
            kv_mode: "sealkv4".into(),
            zero_cuda: true,
            max_context: 65536,
            engine_ready: true,
            uptime_sec: 120.0,
        };
        let metrics = MetricsSnapshot {
            engine: "dyalith-qwen35".into(),
            model: "Qwen3.8-27B-UD-IQ4_XS.gguf".into(),
            arch: "sm_70".into(),
            tp: 4,
            allreduce: "bar1_p2p".into(),
            kv_mode: "sealkv4".into(),
            zero_cuda: true,
            engine_ready: true,
            uptime_sec: 120.0,
            active_requests: 1,
            total_requests: 12,
            total_tokens_generated: 4096,
            last_decode_tok_s: 34.5,
            last_prefill_tok_s: 912.0,
            last_prompt_tokens: 1024,
            last_completion_tokens: 256,
            prefix_cache_hits: 7,
            cached_tokens_total: 8192,
            tool_calls_total: 4,
            max_context: 65536,
            ..Default::default()
        };
        let mut hist = History::new(60);
        hist.push(34.5, 912.0, &[], 0.0, 0.0, 0.0, &[]);
        let frame = render_frame(&FrameState {
            width: 170,
            height: 44,
            theme: Theme::Classic,
            graph_mode: GraphMode::Auto,
            interval_ms: 500,
            state: MonitorState::Online,
            explicit_url: false,
            uptime_sec: 120.0,
            endpoint: "http://127.0.0.1:8095",
            err: None,
            health: &health,
            metrics: &metrics,
            reqs: &[],
            gpus: &[],
            gpu_apps: &[],
            cpu: &CpuSnapshot::default(),
            mem: &MemInfo::default(),
            proc_proof: &ProcProof {
                pid: Some(4242),
                cuda_maps: 0,
                nvidia_fds: 4,
                listen_port: Some(8095),
                mode: RunMode::Server,
                ..Default::default()
            },
            live_tok_s: 34.5,
            live_prefill_tok_s: 0.0,
            hist: &hist,
        });
        assert!(frame.contains("Qwen3.8-27B-UD-IQ4_XS.gguf"));
        assert!(frame.contains("dyalith-qwen35"));
        assert!(frame.contains("sm_70"));
        assert!(frame.contains("TP=4"));
        assert!(frame.contains(":8095"));
        assert!(frame.contains("ONLINE"));
        assert!(frame.contains("decode tok/s"));
        assert!(frame.contains("prefill tok/s"));
        assert!(frame.contains("tool_calls"));
        assert!(frame.contains("prefix_cache"));
        assert!(frame.contains("cached_tokens"));
        assert!(frame.contains("sealkv4"));
        assert!(frame.contains("65,536"));
        assert!(frame.contains("zero_cuda=true"));
        assert!(!frame.contains("DeepSeek"));
        assert!(!frame.contains("Engram"));
    }

    #[test]
    fn test_render_deepseek_on_8090() {
        let health = HealthSnapshot {
            engine: "dyalith".into(),
            model: "DeepSeek-V4.1-Flash-1214".into(),
            zero_cuda: true,
            max_context: 1_048_576,
            engine_ready: true,
            ..Default::default()
        };
        let metrics = MetricsSnapshot {
            engine: "dyalith".into(),
            uptime_sec: 90.0,
            total_requests: 5,
            total_tokens_generated: 1000,
            last_decode_tok_s: 52.0,
            engram_ram_gib: 189.0,
            max_context: 1_048_576,
            ..Default::default()
        };
        let hist = History::new(60);
        let frame = render_frame(&FrameState {
            width: 170,
            height: 44,
            theme: Theme::Classic,
            graph_mode: GraphMode::Auto,
            interval_ms: 500,
            state: MonitorState::Online,
            explicit_url: false,
            uptime_sec: 90.0,
            endpoint: "http://127.0.0.1:8090",
            err: None,
            health: &health,
            metrics: &metrics,
            reqs: &[],
            gpus: &[],
            gpu_apps: &[],
            cpu: &CpuSnapshot::default(),
            mem: &MemInfo::default(),
            proc_proof: &ProcProof::default(),
            live_tok_s: 52.0,
            live_prefill_tok_s: 0.0,
            hist: &hist,
        });
        assert!(frame.contains("DeepSeek-V4.1-Flash-1214"));
        assert!(frame.contains(":8090"));
        assert!(frame.contains("ONLINE"));
        assert!(frame.contains("Engram"));
        assert!(frame.contains("Recent Requests (/api/recent_requests)"));
    }

    #[test]
    fn test_all_four_states_geometry_and_clean_labels() {
        let gpus = vec![
            GpuStat {
                idx: 0,
                name: "Tesla V100S-PCIE-32GB".into(),
                util_pct: 0.0,
                mem_used_mib: 1,
                mem_total_mib: 32768,
                temp_c: 34,
                power_w: 26.0,
                sm_mhz: 135,
                ecc_uncorr: 0,
            },
            GpuStat {
                idx: 1,
                name: "Tesla V100S-PCIE-32GB".into(),
                util_pct: 94.0,
                mem_used_mib: 22480,
                mem_total_mib: 32768,
                temp_c: 64,
                power_w: 215.0,
                sm_mhz: 1597,
                ecc_uncorr: 0,
            },
            GpuStat {
                idx: 2,
                name: "Tesla V100S-PCIE-32GB".into(),
                util_pct: 12.0,
                mem_used_mib: 1,
                mem_total_mib: 32768,
                temp_c: 35,
                power_w: 28.0,
                sm_mhz: 135,
                ecc_uncorr: 0,
            },
            GpuStat {
                idx: 3,
                name: "Tesla V100S-PCIE-32GB".into(),
                util_pct: 0.0,
                mem_used_mib: 1,
                mem_total_mib: 32768,
                temp_c: 33,
                power_w: 25.0,
                sm_mhz: 135,
                ecc_uncorr: 0,
            },
        ];
        let cpu = CpuSnapshot {
            per_core_pct: (0..44).map(|i| (i, if i % 3 == 0 { 72.0 } else { 8.0 })).collect(),
            total_pct: 32.5,
            io_core0_pct: 4.2,
            avx_workers_pct: 38.1,
            gpu_drv_pct: 19.4,
            smt_pct: 1.2,
            physical_count: 44,
        };
        let mem = MemInfo {
            total_gib: 251.4,
            avail_gib: 198.2,
            cached_gib: 24.5,
            swap_used_gib: 0.0,
            swap_total_gib: 8.0,
        };
        let ds4_health = HealthSnapshot {
            engine: "dyalith".into(),
            model: "DeepSeek-V4.1-Flash-1214".into(),
            tp: 4,
            zero_cuda: true,
            max_context: 1_048_576,
            engine_ready: true,
            uptime_sec: 125.0,
            ..Default::default()
        };
        let ds4_metrics = MetricsSnapshot {
            engine: "dyalith".into(),
            model: "DeepSeek-V4.1-Flash-1214".into(),
            tp: 4,
            zero_cuda: true,
            engine_ready: true,
            uptime_sec: 125.0,
            total_requests: 8,
            total_tokens_generated: 4096,
            last_decode_tok_s: 52.3,
            last_prefill_tok_s: 2840.0,
            gpu_hit_rate: 0.892,
            lru_resident: 6100,
            lru_capacity: 6332,
            slot_positions: vec![1200, 0, 0, 0],
            engram_ram_gib: 189.0,
            max_context: 1_048_576,
            ..Default::default()
        };
        let q35_health = HealthSnapshot {
            engine: "dyalith-qwen35".into(),
            model: "Qwen3.8-27B-UD-IQ4_XS.gguf".into(),
            arch: "sm_70".into(),
            tp: 1,
            allreduce: "none(tp1)".into(),
            kv_mode: "sealkv4".into(),
            zero_cuda: true,
            max_context: 65536,
            engine_ready: true,
            uptime_sec: 45.0,
        };
        let q35_metrics = MetricsSnapshot {
            engine: "dyalith-qwen35".into(),
            model: "Qwen3.8-27B-UD-IQ4_XS.gguf".into(),
            arch: "sm_70".into(),
            tp: 1,
            allreduce: "none(tp1)".into(),
            kv_mode: "sealkv4".into(),
            zero_cuda: true,
            engine_ready: true,
            uptime_sec: 45.0,
            total_requests: 3,
            total_tokens_generated: 512,
            last_decode_tok_s: 36.2,
            last_prefill_tok_s: 910.0,
            max_context: 65536,
            ..Default::default()
        };
        let gpu_apps = vec![GpuApp {
            pid: 33445,
            name: "llama-bench".into(),
            mem_used_mib: 18636,
        }];
        let mut hist = History::new(60);
        hist.push(52.3, 2840.0, &gpus, 89.2, 9.2, 38.1, &[]);
        let empty_h = HealthSnapshot::default();
        let empty_m = MetricsSnapshot::default();
        let online_proc = ProcProof {
            pid: Some(4242),
            cuda_maps: 0,
            nvidia_fds: 4,
            rss_gib: 14.3,
            mode: RunMode::Server,
            listen_port: Some(18092),
            ..Default::default()
        };
        let boot_proc = ProcProof {
            pid: Some(11111),
            cuda_maps: 0,
            nvidia_fds: 2,
            rss_gib: 8.6,
            mode: RunMode::Server,
            model_hint: "Qwen4-35B-A3B".into(),
            ..Default::default()
        };
        let cli_proc = ProcProof {
            pid: Some(98765),
            cuda_maps: 0,
            nvidia_fds: 4,
            rss_gib: 18.2,
            mode: RunMode::CliRun,
            model_hint: "Qwen3.8-27B-UD-IQ4_XS.gguf".into(),
            gpus_hint: Some("0,1,2,3".into()),
            ..Default::default()
        };

        for (w, h) in [(100, 32), (120, 36), (140, 38), (160, 44), (180, 45), (200, 50)] {
            // State A (DS4 online on :18092)
            let f_ds4 = render_frame(&FrameState {
                width: w,
                height: h,
                theme: Theme::Classic,
                graph_mode: GraphMode::Auto,
                interval_ms: 500,
                state: MonitorState::Online,
                explicit_url: false,
                uptime_sec: 125.0,
                endpoint: "http://127.0.0.1:18092",
                err: None,
                health: &ds4_health,
                metrics: &ds4_metrics,
                reqs: &[],
                gpus: &gpus,
                gpu_apps: &[],
                cpu: &cpu,
                mem: &mem,
                proc_proof: &online_proc,
                live_tok_s: 52.3,
                live_prefill_tok_s: 0.0,
                hist: &hist,
            });
            assert_frame_geometry(&f_ds4, w, h, "ONLINE-DS4");
            let c_ds4 = strip_ansi(&f_ds4);
            assert!(c_ds4.contains("ONLINE"));
            assert!(c_ds4.contains(":18092"));
            assert!(c_ds4.contains("22480/32768"), "must show peak VRAM (GPU 1), not GPU 0!");

            // State A (Qwen3.5 TP=1)
            let f_q35 = render_frame(&FrameState {
                width: w,
                height: h,
                theme: Theme::Classic,
                graph_mode: GraphMode::Auto,
                interval_ms: 500,
                state: MonitorState::Online,
                explicit_url: false,
                uptime_sec: 45.0,
                endpoint: "http://127.0.0.1:8095",
                err: None,
                health: &q35_health,
                metrics: &q35_metrics,
                reqs: &[],
                gpus: &gpus,
                gpu_apps: &[],
                cpu: &cpu,
                mem: &mem,
                proc_proof: &online_proc,
                live_tok_s: 36.2,
                live_prefill_tok_s: 0.0,
                hist: &hist,
            });
            assert_frame_geometry(&f_q35, w, h, "ONLINE-Q35");
            assert!(strip_ansi(&f_q35).contains("22480/32768"));

            // State B (BOOTING)
            let f_boot = render_frame(&FrameState {
                width: w,
                height: h,
                theme: Theme::Classic,
                graph_mode: GraphMode::Auto,
                interval_ms: 500,
                state: MonitorState::Booting,
                explicit_url: false,
                uptime_sec: 9.0,
                endpoint: "",
                err: None,
                health: &empty_h,
                metrics: &empty_m,
                reqs: &[],
                gpus: &gpus,
                gpu_apps: &[],
                cpu: &cpu,
                mem: &mem,
                proc_proof: &boot_proc,
                live_tok_s: 0.0,
                live_prefill_tok_s: 0.0,
                hist: &hist,
            });
            assert_frame_geometry(&f_boot, w, h, "BOOTING");
            let c_boot = strip_ansi(&f_boot);
            assert!(c_boot.contains("BOOTING"));
            assert!(!c_boot.contains("OFFLINE"));
            assert!(!c_boot.contains(":8090"));
            assert!(!c_boot.contains("pid=remote"));
            assert!(!c_boot.contains("DeepSeek"));

            // State C (CLI ACTIVE)
            let f_cli = render_frame(&FrameState {
                width: w,
                height: h,
                theme: Theme::Classic,
                graph_mode: GraphMode::Auto,
                interval_ms: 500,
                state: MonitorState::CliActive,
                explicit_url: false,
                uptime_sec: 22.0,
                endpoint: "",
                err: None,
                health: &empty_h,
                metrics: &empty_m,
                reqs: &[],
                gpus: &gpus,
                gpu_apps: &[],
                cpu: &cpu,
                mem: &mem,
                proc_proof: &cli_proc,
                live_tok_s: 0.0,
                live_prefill_tok_s: 0.0,
                hist: &hist,
            });
            assert_frame_geometry(&f_cli, w, h, "CLI-ACTIVE");
            let c_cli = strip_ansi(&f_cli);
            assert!(c_cli.contains("CLI ACTIVE"));
            assert!(c_cli.contains("cuda_maps=0"));
            assert!(!c_cli.contains("OFFLINE"));
            assert!(!c_cli.contains(":8090"));
            assert!(!c_cli.contains("pid=remote"));
            assert!(!c_cli.contains("DeepSeek"));

            // State D (IDLE + GPU busy)
            let f_idle = render_frame(&FrameState {
                width: w,
                height: h,
                theme: Theme::Classic,
                graph_mode: GraphMode::Auto,
                interval_ms: 500,
                state: MonitorState::Idle,
                explicit_url: false,
                uptime_sec: 3.0,
                endpoint: "",
                err: None,
                health: &empty_h,
                metrics: &empty_m,
                reqs: &[],
                gpus: &gpus,
                gpu_apps: &gpu_apps,
                cpu: &cpu,
                mem: &mem,
                proc_proof: &ProcProof::default(),
                live_tok_s: 0.0,
                live_prefill_tok_s: 0.0,
                hist: &hist,
            });
            assert_frame_geometry(&f_idle, w, h, "IDLE-BUSY");
            let c_idle = strip_ansi(&f_idle);
            assert!(c_idle.contains("IDLE (no dyalith process)"));
            assert!(c_idle.contains("GPU busy: llama-bench (pid 33445 · 18.2 GiB)"));
            assert!(!c_idle.contains("pid=remote"));
            assert!(!c_idle.contains("127.0.0.1:8090"));
            assert!(!c_idle.contains("OFFLINE"));
            assert!(!c_idle.contains("DeepSeek"));
        }
    }
}
