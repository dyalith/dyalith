//! Classic btop/htop-style ANSI terminal UI renderer for Dyalith.
//! Uses clean Unicode box drawing, 2x4 Braille waveforms, fractional core meters,
//! and authentic classic terminal colors (no neon AI-slop styling).

use std::collections::VecDeque;

use crate::braille::{render_bar_parts, render_braille_graph, render_sparkline};
use crate::http::{HealthSnapshot, MetricsSnapshot, RecentRequest};
use crate::sysinfo::{CpuSnapshot, GpuStat, MemInfo, ProcProof};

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
        push_cap(&mut self.gpu_avg, avg_g, self.max_len);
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
    pub endpoint: &'a str,
    pub err: Option<&'a str>,
    pub health: &'a HealthSnapshot,
    pub metrics: &'a MetricsSnapshot,
    pub reqs: &'a [RecentRequest],
    pub gpus: &'a [GpuStat],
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
    //  - Row 1 (Inference + GPUs): ~30% (min 10, max 15)
    //  - Row 2 (CPU 43+1 + Context/Expert Pool): ~34% (min 11, max 17)
    //  - Row 3 (Recent Requests table): remaining rows (min 6)
    let avail_h = h.saturating_sub(1);
    let r1_h = ((avail_h * 30) / 100).clamp(10, 14);
    let r2_h = ((avail_h * 36) / 100).clamp(11, 16);
    let r3_h = avail_h.saturating_sub(r1_h + r2_h).max(6);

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

fn render_header(st: &FrameState<'_>, w: usize) -> String {
    let th = st.theme;
    let model = if st.health.model.is_empty() {
        "DeepSeek-V4.1-Flash-1214"
    } else {
        &st.health.model
    };
    let pid_str = st
        .proc_proof
        .pid
        .map(|p| format!("pid={p}"))
        .unwrap_or_else(|| "pid=remote".to_string());
    let cuda_badge = if st.proc_proof.pid.is_some() {
        format!(
            "cuda_maps={} nv_fds={}",
            st.proc_proof.cuda_maps, st.proc_proof.nvidia_fds
        )
    } else if st.health.zero_cuda {
        "zero_cuda=true".to_string()
    } else {
        st.endpoint.to_string()
    };
    let state_tag = if let Some(e) = st.err {
        if e.contains("connect") {
            if let Some(pid) = st.proc_proof.pid {
                format!("{}BOOTING (pid={pid}){}", th.warn(), th.text())
            } else {
                format!("{}OFFLINE (retrying){}", th.warn(), th.text())
            }
        } else {
            format!("{}ERR: {}{}", th.hot(), truncate_chars(e, 24), th.text())
        }
    } else if st.metrics.active_prefill_total > 0 {
        let pct = 100.0 * (st.metrics.active_prefill_done as f64)
            / (st.metrics.active_prefill_total.max(1) as f64);
        format!(
            "{}PREFILL {:.1}K/{:.1}K ({:.0}%){}",
            th.warn(),
            st.metrics.active_prefill_done as f64 / 1000.0,
            st.metrics.active_prefill_total as f64 / 1000.0,
            pct.clamp(0.0, 100.0),
            th.text()
        )
    } else if st.metrics.active_requests > 0 {
        format!(
            "{}DECODE(B={}){}",
            th.ok(),
            st.metrics.active_batch_size.max(1),
            th.text()
        )
    } else {
        format!("{}IDLE{}", th.dim(), th.text())
    };
    let left = format!(
        " {}dyatop{}  {}  {}│{}  {}  {}│{}  {}{}{}  {}│{}  {}  {}│{}  up {}",
        th.title(),
        th.text(),
        model,
        th.dim(),
        th.text(),
        pid_str,
        th.dim(),
        th.text(),
        th.ok(),
        cuda_badge,
        th.text(),
        th.dim(),
        th.text(),
        state_tag,
        th.dim(),
        th.text(),
        fmt_uptime(st.metrics.uptime_sec),
    );
    let right = format!(
        "{}{}ms  [g:{}] [t:{}] [+/-] [r] [q]{} ",
        th.dim(),
        st.interval_ms,
        st.graph_mode.name(),
        th.name(),
        "\x1b[0m"
    );
    let lw = vis_len(&left);
    let rw = vis_len(&right);
    let pad = w.saturating_sub(lw + rw);
    format!(
        "\x1b[48;5;234m{}{}{}\x1b[0m",
        left,
        " ".repeat(pad),
        right
    )
}

fn render_inference_panel(st: &FrameState<'_>, w: usize, h: usize) -> Vec<String> {
    let th = st.theme;
    let inner_w = w.saturating_sub(2);
    let inner_h = h.saturating_sub(2);
    let m = st.metrics;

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

    // Line 0: ALWAYS show BOTH Decode and Prefill clearly
    let line0 = format!(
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
    );
    rows.push(line0);

    // Line 1: During live prefill show crisp live progress bar + ETA; otherwise jitter/TTFT/TreeSpark/CED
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
            let pbar_w = inner_w.saturating_sub(58).clamp(10, 38);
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
        } else {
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
    let hdr_right = format!("{:.0}% avg · {:.0}W · ECC {}", avg_u, total_pwr, total_ecc);

    let mut rows = Vec::with_capacity(inner_h);
    let bar_w = inner_w.saturating_sub(62).clamp(8, 22);

    for (idx, g) in st.gpus.iter().take(4).enumerate() {
        let short_name = shorten_gpu_name(&g.name);
        let ucol = th.load_color(g.util_pct);
        let tcol = th.temp_color(g.temp_c);
        let (bf, bt) = render_bar_parts(g.util_pct / 100.0, bar_w);
        let used_cols = 47 + bar_w;
        let spark_w = inner_w.saturating_sub(used_cols + 2);
        let spark = if spark_w >= 5 {
            let svals: Vec<f64> = st.hist.gpu_each[idx].iter().copied().collect();
            format!(
                " {}{}{}",
                th.accent(),
                render_sparkline(&svals, spark_w.min(18), 0.0, 100.0),
                th.text()
            )
        } else {
            String::new()
        };
        let ecc_col = if g.ecc_uncorr == 0 { th.ok() } else { th.hot() };
        rows.push(format!(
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
            spark,
        ));
    }
    if st.gpus.is_empty() {
        rows.push(format!(" {}nvidia-smi unavailable{}", th.dim(), th.text()));
    }

    // Remaining vertical space: aggregate GPU utilization Braille graph
    let gh = inner_h.saturating_sub(rows.len() + 1);
    if gh >= 2 && inner_w > 12 {
        let util_lbl = if st.gpus.len() == 1 {
            "1-GPU util %".to_string()
        } else {
            format!("{}-GPU avg util %", st.gpus.len().max(1))
        };
        rows.push(format!(
            " {}{} (0..100%)   VRAM {}/{} MiB/GPU{}",
            th.dim(),
            util_lbl,
            st.gpus.first().map(|g| g.mem_used_mib).unwrap_or(0),
            st.gpus.first().map(|g| g.mem_total_mib).unwrap_or(32768),
            th.text()
        ));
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

    let gpu_title = format_gpu_panel_title(&st.gpus);
    box_panel(&gpu_title, &hdr_right, &rows, w, h, th)
}

pub(crate) fn format_gpu_panel_title(gpus: &[GpuStat]) -> String {
    if gpus.is_empty() {
        return "GPUs · 0 CUDA".to_string();
    }
    let n = gpus.len();
    let raw = gpus[0].name.trim();
    let lower = raw.to_ascii_lowercase();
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

    let hdr_right = format!(
        "tot {:4.1}% · AVX(43) {:4.1}% · IO0 {:3.1}% · SMT {:3.1}%",
        cpu.total_pct, cpu.avx_workers_pct, cpu.io_core0_pct, cpu.smt_pct
    );

    let mut rows = Vec::with_capacity(inner_h);

    // Bucket summary line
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
    let mbar_w = inner_w.saturating_sub(38).clamp(10, 42);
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
    rows.push(format!(
        " {}Proc  {} rss={:.1} GiB · cache={:.1} GiB · swap={:.2}/{:.2} GiB",
        th.dim(),
        th.text(),
        st.proc_proof.rss_gib,
        mem.cached_gib,
        mem.swap_used_gib,
        mem.swap_total_gib,
    ));

    box_panel("CPU · 43+1 Core Isolation & Memory", &hdr_right, &rows, w, h, th)
}

fn render_ctx_expert_panel(st: &FrameState<'_>, w: usize, h: usize) -> Vec<String> {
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
    let inner_h = h.saturating_sub(2);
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
            endpoint: "http://127.0.0.1:8090",
            err: None,
            health: &health,
            metrics: &metrics,
            reqs: &reqs,
            gpus: &[],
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
            endpoint: "http://127.0.0.1:8090",
            err: None,
            health: &health,
            metrics: &metrics,
            reqs: &reqs,
            gpus: &[],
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
            endpoint: "http://127.0.0.1:8090",
            err: None,
            health: &health,
            metrics: &pf_metrics,
            reqs: &[],
            gpus: &[],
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

        // Booting state (dyalith PID alive, HTTP port not yet bound) must show amber BOOTING, not red ERR!
        let boot_proc = ProcProof {
            pid: Some(753541),
            cuda_maps: 0,
            nvidia_fds: 7,
            rss_gib: 0.0,
        };
        let boot_frame = render_frame(&FrameState {
            width: 180,
            height: 44,
            theme: Theme::Classic,
            graph_mode: GraphMode::Auto,
            interval_ms: 500,
            endpoint: "http://127.0.0.1:8090",
            err: Some("connect 127.0.0.1:8090: Connection refused"),
            health: &health,
            metrics: &metrics,
            reqs: &[],
            gpus: &[],
            cpu: &CpuSnapshot::default(),
            mem: &MemInfo::default(),
            proc_proof: &boot_proc,
            live_tok_s: 0.0,
            live_prefill_tok_s: 0.0,
            hist: &hist,
        });
        assert!(boot_frame.contains("BOOTING (pid=753541)"));
        assert!(!boot_frame.contains("ERR:"));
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
}
