//! Embedded Zero-CDN Dark WebUI (`GET /`) for Dyalith.
//!
//! Pure HTML5 + CSS3 + vanilla JS compiled directly into the Rust binary (ZERO external CDNs,
//! ZERO Node/npm, ZERO Python, ZERO CUDA):
//! - **Chat Tab**: multi-turn SSE streaming chat, collapsible `<think>` reasoning drawer, Stop cancel,
//!   parallel slot switcher, sampling/reasoning/ablation/DSpark controls, live per-message `tok/s`.
//! - **Launcher & Config Tab**: full Project Maya v1.2.39 parity editor, uncapped `>1M` context (`2M`, `4M+`)
//!   with native-1M dynamic YaRN annotation, live VRAM/RAM bar calculator (`/api/budget`), JSON preset
//!   import/export, CLI flag generator, and hot Apply & Reload (`/api/reload`).
//! - **Telemetry Tab**: live 4× Volta hardware cards (VRAM, temp, power, util, ECC=0) + engine metrics.

pub const WEBUI_HTML: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dyalith · Bare-Metal Zero-CUDA Inference</title>
<style>
:root {
  --bg: #0a0e16;
  --panel: #111827;
  --panel2: #172033;
  --border: #25324b;
  --text: #e5edf8;
  --muted: #8ea0bd;
  --accent: #38bdf8;
  --green: #10b981;
  --amber: #f59e0b;
  --red: #ef4444;
  --purple: #a78bfa;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: system-ui, -apple-system, Segoe UI, Roboto, Ubuntu, sans-serif;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 14px; }
body { display: flex; flex-direction: column; overflow: hidden; }
header {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); flex-shrink: 0;
}
.brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; letter-spacing: 0.2px; }
.dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
.dot.busy { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
.dot.err { background: var(--red); box-shadow: 0 0 8px var(--red); }
.badges { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.badge {
  font-family: var(--mono); font-size: 11px; padding: 3px 8px; border-radius: 999px;
  background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
}
.badge.green { color: var(--green); border-color: rgba(16,185,129,0.4); background: rgba(16,185,129,0.1); }
.badge.cyan { color: var(--accent); border-color: rgba(56,189,248,0.4); background: rgba(56,189,248,0.1); }
.badge.amber { color: var(--amber); border-color: rgba(245,158,11,0.4); background: rgba(245,158,11,0.1); }
.badge.purple { color: var(--purple); border-color: rgba(167,139,250,0.4); background: rgba(167,139,250,0.1); }
.tabs { display: flex; gap: 6px; }
.tab-btn {
  background: transparent; color: var(--muted); border: 1px solid var(--border);
  padding: 6px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px;
}
.tab-btn.active { background: rgba(56,189,248,0.15); color: var(--accent); border-color: var(--accent); }
.tab-btn:hover { color: var(--text); }
main { flex: 1; min-height: 0; display: flex; overflow: hidden; }
.view { display: none; flex: 1; min-height: 0; overflow: hidden; }
.view.active { display: flex; }

/* Chat View */
.chat-layout { display: flex; flex: 1; min-height: 0; width: 100%; }
.chat-sidebar {
  width: 280px; background: var(--panel); border-right: 1px solid var(--border);
  padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; flex-shrink: 0;
}
.chat-main { flex: 1; display: flex; flex-direction: column; min-width: 0; min-height: 0; }
.messages { flex: 1; overflow-y: auto; padding: 18px 24px; display: flex; flex-direction: column; gap: 14px; }
.msg {
  max-width: 900px; padding: 12px 16px; border-radius: 12px; line-height: 1.55;
  border: 1px solid var(--border); white-space: pre-wrap; word-break: break-word;
}
.msg.user { align-self: flex-end; background: #16243d; border-color: #28426e; }
.msg.assistant { align-self: flex-start; background: var(--panel); width: 100%; }
.msg-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 11px; color: var(--muted); font-family: var(--mono); }
.think-box {
  margin-bottom: 10px; border: 1px solid rgba(167,139,250,0.35); border-radius: 8px;
  background: rgba(167,139,250,0.06); overflow: hidden;
}
.think-box summary {
  cursor: pointer; padding: 6px 10px; font-family: var(--mono); font-size: 12px;
  color: var(--purple); user-select: none; list-style: none;
}
.think-body {
  padding: 8px 12px; border-top: 1px solid rgba(167,139,250,0.2);
  color: #c4b5fd; font-size: 13px; white-space: pre-wrap;
}
.msg-stats { margin-top: 8px; padding-top: 6px; border-top: 1px solid var(--border); font-family: var(--mono); font-size: 11px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 10px; }
.composer {
  padding: 12px 24px 16px; background: var(--panel); border-top: 1px solid var(--border);
  display: flex; flex-direction: column; gap: 8px;
}
.composer-row { display: flex; gap: 10px; align-items: flex-end; }
textarea, input[type="text"], input[type="number"], input[type="password"], select {
  background: var(--bg); color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; font-family: inherit; font-size: 13px; width: 100%;
}
textarea { resize: vertical; min-height: 54px; max-height: 200px; font-family: var(--sans); }
textarea:focus, input:focus, select:focus { outline: none; border-color: var(--accent); }
.btn {
  padding: 8px 14px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--panel2); color: var(--text); cursor: pointer; font-weight: 600; font-size: 13px;
  white-space: nowrap;
}
.btn.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
.btn.primary:hover { background: #0369a1; }
.btn.danger { background: rgba(239,68,68,0.18); border-color: var(--red); color: #fca5a5; }
.btn.green { background: rgba(16,185,129,0.2); border-color: var(--green); color: #6ee7b7; }
.btn:disabled { opacity: 0.45; cursor: not-allowed; }
.field { display: flex; flex-direction: column; gap: 4px; }
.field label { font-size: 11px; color: var(--muted); font-family: var(--mono); display: flex; justify-content: space-between; }
.row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
.chk { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--text); cursor: pointer; }
.chk input { width: auto; }

/* Config & Telemetry scrollable containers */
.scroll-page { flex: 1; overflow-y: auto; padding: 18px 24px; display: flex; flex-direction: column; gap: 16px; width: 100%; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
.grid4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }
.card {
  background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  display: flex; flex-direction: column; gap: 12px;
}
.card h3 { margin: 0; font-size: 14px; color: var(--accent); font-family: var(--mono); display: flex; justify-content: space-between; align-items: center; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip {
  font-family: var(--mono); font-size: 11px; padding: 4px 8px; border-radius: 6px;
  background: var(--bg); border: 1px solid var(--border); color: var(--muted); cursor: pointer;
}
.chip:hover, .chip.active { border-color: var(--accent); color: var(--accent); background: rgba(56,189,248,0.12); }
.bar-wrap { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; height: 22px; overflow: hidden; display: flex; }
.bar-seg { height: 100%; transition: width 0.2s ease; }
.bar-legend { display: flex; flex-wrap: wrap; gap: 10px; font-family: var(--mono); font-size: 11px; color: var(--muted); }
.sw { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
.warn-box {
  background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.45);
  color: #fde68a; border-radius: 8px; padding: 10px 12px; font-size: 12px; line-height: 1.5;
}
.err-box {
  background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.5);
  color: #fecaca; border-radius: 8px; padding: 10px 12px; font-size: 12px;
}
.kpi { font-family: var(--mono); font-size: 22px; font-weight: 700; color: var(--text); }
.kpi-sub { font-family: var(--mono); font-size: 11px; color: var(--muted); }
.mono { font-family: var(--mono); }
.cli-box {
  background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px;
  font-family: var(--mono); font-size: 11px; color: #93c5fd; word-break: break-all;
}
@media (max-width: 820px) {
  .chat-sidebar { display: none; }
}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span id="statusDot" class="dot"></span>
    <span>Dyalith</span>
    <span class="badge green">0 CUDA · Pure Rust sm_70</span>
    <span id="hdrModel" class="badge cyan">DeepSeek-V4.1-Flash</span>
    <span id="hdrKv" class="badge">KV: --</span>
    <span id="hdrAblate" class="badge purple" style="display:none">Ablate</span>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('chat')">Chat</button>
    <button class="tab-btn" onclick="switchTab('config')">Launcher &amp; Config</button>
    <button class="tab-btn" onclick="switchTab('telemetry')">4× Volta Telemetry</button>
  </div>
</header>

<main>
  <!-- TAB 1: CHAT -->
  <section id="view-chat" class="view active">
    <div class="chat-layout">
      <aside class="chat-sidebar">
        <div class="row2">
          <button class="btn" onclick="newChat()">+ New Chat</button>
          <select id="slotSelect" title="Parallel KV Slot"></select>
        </div>
        <div class="field" style="padding:8px;border:1px solid var(--border);border-radius:8px;background:var(--panel2);gap:6px;">
          <label><span>.brain Switcher (VTBRN001)</span><span id="brainStatus" style="color:var(--accent)">ephemeral</span></label>
          <select id="brainSelect" onchange="onBrainSelectChange()" title="Saved .brain containers">
            <option value="">(none / ephemeral)</option>
          </select>
          <input type="text" id="brainNameInput" placeholder="brain name (e.g. sre-prod)">
          <div class="row3">
            <button class="btn" style="padding:5px 6px;font-size:11px" onclick="brainAction('load')">Load</button>
            <button class="btn green" style="padding:5px 6px;font-size:11px" onclick="brainAction('save')">Save</button>
            <button class="btn danger" style="padding:5px 6px;font-size:11px" onclick="brainAction('reset')">Reset</button>
          </div>
          <div class="row2">
            <label class="chk"><input type="checkbox" id="chatStateful"> Stateful</label>
            <label class="chk"><input type="checkbox" id="chatPersist"> Auto-Persist</label>
          </div>
        </div>
        <div class="field">
          <label>System Prompt</label>
          <textarea id="sysPrompt" rows="2" placeholder="Optional system instruction..."></textarea>
        </div>
        <div class="field">
          <label>Reasoning Effort</label>
          <select id="chatReasoning">
            <option value="none">none (direct answer)</option>
            <option value="low">low (budget 50)</option>
            <option value="medium">medium (budget 75)</option>
            <option value="high">high (budget 75)</option>
            <option value="max">max (budget 100)</option>
          </select>
        </div>
        <div class="row2">
          <div class="field">
            <label>Ablate</label>
            <select id="chatAblate">
              <option value="default">Default</option>
              <option value="on">Force ON</option>
              <option value="off">Force OFF</option>
            </select>
          </div>
          <div class="field">
            <label>Ablate Scale</label>
            <input type="number" id="chatAblateScale" step="0.1" value="1.0">
          </div>
        </div>
        <div class="row2">
          <div class="field">
            <label>Temperature</label>
            <input type="number" id="chatTemp" step="0.05" min="0" max="2" value="0.0">
          </div>
          <div class="field">
            <label>Max Tokens</label>
            <input type="number" id="chatMaxTok" min="1" max="65536" value="512">
          </div>
        </div>
        <div class="row2">
          <div class="field">
            <label>Top-P</label>
            <input type="number" id="chatTopP" step="0.05" min="0" max="1" value="1.0">
          </div>
          <div class="field">
            <label>Top-K (0=off)</label>
            <input type="number" id="chatTopK" min="0" value="0">
          </div>
        </div>
        <div class="row2">
          <div class="field">
            <label>Min-P</label>
            <input type="number" id="chatMinP" step="0.02" min="0" max="1" value="0.0">
          </div>
          <div class="field">
            <label>Repeat Penalty</label>
            <input type="number" id="chatRepPen" step="0.05" min="0.5" max="2" value="1.0">
          </div>
        </div>
        <div class="row2">
          <div class="field">
            <label>Seed (blank=rand)</label>
            <input type="number" id="chatSeed" placeholder="42">
          </div>
          <div class="field">
            <label>DSpark</label>
            <select id="chatDspark">
              <option value="default">Engine Default</option>
              <option value="on">ON (M=6)</option>
              <option value="off">OFF (Raw M=1)</option>
            </select>
          </div>
        </div>
        <div class="field">
          <label>API Key (if server requires auth)</label>
          <input type="password" id="apiKeyInput" placeholder="Bearer token (optional)" onchange="localStorage.setItem('dyalith_api_key', this.value)">
        </div>
      </aside>
      <div class="chat-main">
        <div id="messages" class="messages">
          <div class="msg assistant">
            <div class="msg-head"><span>SYSTEM · ZERO-CUDA DYALITH</span><span id="welcomeInfo">Ready</span></div>
            Bare-metal pure-Rust <code>sm_70</code> DeepSeek-V4.1-Flash-1214 server online.
            Supports multi-turn streaming, collapsible <code>&lt;think&gt;</code> reasoning, DSpark M=6 speculation, refusal ablation toggle, and uncapped &gt;1M YaRN context.
          </div>
        </div>
        <div class="composer">
          <div class="composer-row">
            <textarea id="promptInput" placeholder="Ask anything in English or Russian... (Ctrl+Enter to send)" onkeydown="if(event.key==='Enter'&&(event.ctrlKey||event.metaKey)){event.preventDefault();sendChat();}"></textarea>
            <button id="sendBtn" class="btn primary" onclick="sendChat()">Send</button>
            <button id="stopBtn" class="btn danger" onclick="stopChat()" disabled>Stop</button>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: LAUNCHER & CONFIG -->
  <section id="view-config" class="view">
    <div class="scroll-page">
      <div class="card">
        <h3>
          <span>Live 4× Volta VRAM &amp; Host RAM Budget Calculator</span>
          <span id="budgetStatus" class="badge green">OK</span>
        </h3>
        <div class="field">
          <label><span>Per-GPU VRAM (32 GiB Volta)</span><span id="vramSummary">--</span></label>
          <div class="bar-wrap" id="vramBar"></div>
          <div class="bar-legend" id="vramLegend"></div>
        </div>
        <div class="field">
          <label><span>Host RAM (Engram 189.2 GiB + KV Archive)</span><span id="ramSummary">--</span></label>
          <div class="bar-wrap" id="ramBar"></div>
          <div class="bar-legend" id="ramLegend"></div>
        </div>
        <div id="budgetWarnings"></div>
        <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
          <button class="btn green" id="reloadBtn" onclick="applyAndReload()">Apply &amp; Reload Engine</button>
          <button class="btn" onclick="exportPreset()">Export Preset JSON</button>
          <button class="btn" onclick="document.getElementById('importFile').click()">Import Preset JSON</button>
          <input type="file" id="importFile" accept=".json" style="display:none" onchange="importPreset(event)">
          <span id="reloadMsg" class="mono" style="font-size:12px;color:var(--muted)"></span>
        </div>
      </div>

      <div class="grid2">
        <div class="card">
          <h3><span>Context Window &amp; KV Cache (No 1M Cap)</span><span id="yarnBadge" class="badge cyan">YaRN 16.0×</span></h3>
          <div class="field">
            <label><span>Max Context Tokens (Native 1M = 1,048,576; &gt;1M uses dynamic YaRN)</span></label>
            <div class="chips" id="ctxChips">
              <span class="chip" onclick="setCtx(8192)">8K</span>
              <span class="chip" onclick="setCtx(32768)">32K</span>
              <span class="chip" onclick="setCtx(131072)">128K</span>
              <span class="chip" onclick="setCtx(262144)">256K</span>
              <span class="chip" onclick="setCtx(524288)">512K</span>
              <span class="chip" onclick="setCtx(1048576)">1M (native)</span>
              <span class="chip" onclick="setCtx(2097152)">2M (YaRN 32×)</span>
              <span class="chip" onclick="setCtx(4194304)">4M (YaRN 64×)</span>
              <span class="chip" onclick="setCtx(10485760)">10M (YaRN 160×)</span>
            </div>
            <input type="number" id="cfgMaxCtx" min="512" step="1024" oninput="scheduleBudget()">
          </div>
          <div class="row3">
            <div class="field">
              <label>KV Mode</label>
              <select id="cfgKvMode" onchange="scheduleBudget()">
                <option value="resident">resident (GPU)</option>
                <option value="streaming">streaming (RAM+GPU)</option>
              </select>
            </div>
            <div class="field">
              <label>KV Format</label>
              <select id="cfgKvFmt" onchange="scheduleBudget()">
                <option value="fp4">fp4 (official 288B/slot VRAM)</option>
                <option value="turboquant">turboquant (WHT+QJL 10M RAM)</option>
                <option value="int8">int8 (2.0× smaller)</option>
                <option value="fp16">fp16 (lossless)</option>
              </select>
            </div>
            <div class="field">
              <label>YaRN Factor (blank=auto)</label>
              <input type="number" id="cfgYarn" step="0.5" placeholder="auto" oninput="scheduleBudget()">
            </div>
          </div>
          <div class="row3">
            <div class="field">
              <label>Parallel Slots</label>
              <input type="number" id="cfgParallel" min="1" max="32" oninput="scheduleBudget()">
            </div>
            <div class="field">
              <label>Prefill Chunk</label>
              <input type="number" id="cfgPrefillChunk" min="1" max="64" oninput="scheduleBudget()">
            </div>
            <div class="field">
              <label>Reasoning Default</label>
              <select id="cfgReasoning" onchange="scheduleBudget()">
                <option value="none">none</option>
                <option value="low">low</option>
                <option value="medium">medium</option>
                <option value="high">high</option>
                <option value="max">max</option>
              </select>
            </div>
          </div>
          <label class="chk"><input type="checkbox" id="cfgFastPrefill" onchange="scheduleBudget()"> Fast HMMA.884 M=64 Prefill</label>
          <div class="row2">
            <div class="field">
              <label>DSA Recency-Eps (0=0-LSB exact)</label>
              <input type="number" id="cfgDsaRecencyEps" step="0.0001" min="0" max="1" value="0.0" oninput="scheduleBudget()">
            </div>
            <div class="field">
              <label>DSA 2-Phase Head Filter (0=off)</label>
              <input type="number" id="cfgDsaHeadFilter" min="0" max="31" value="0" oninput="scheduleBudget()">
            </div>
          </div>
          <div class="field">
            <label>RAM KV Shadow Cache (GiB, 0=off, auto-spills &ge;16K slots)</label>
            <input type="number" id="cfgKvShadowRam" min="0" max="256" value="8" oninput="scheduleBudget()">
          </div>
        </div>

        <div class="card">
          <h3><span>VRAM Expert Pool, Host RAM &amp; Hardware</span></h3>
          <div class="field">
            <label>Model Directory (NVMe RAID0 recommended)</label>
            <input type="text" id="cfgModelDir" oninput="scheduleBudget()">
          </div>
          <div class="field">
            <label>.brain Directory (--brain-dir, VTBRN001 SHA-256)</label>
            <input type="text" id="cfgBrainDir" oninput="scheduleBudget()">
          </div>
          <div class="row3">
            <div class="field">
              <label>GPUs (comma list)</label>
              <input type="text" id="cfgGpus" oninput="scheduleBudget()">
            </div>
            <div class="field">
              <label>Expert Slots ("auto" or N)</label>
              <input type="text" id="cfgExpertSlots" oninput="scheduleBudget()">
            </div>
            <div class="field">
              <label>VRAM Reserve (MiB)</label>
              <input type="number" id="cfgVramRes" min="256" step="128" oninput="scheduleBudget()">
            </div>
          </div>
          <div class="row3">
            <div class="field">
              <label>Prewarm / Layer</label>
              <input type="number" id="cfgPrewarm" min="0" max="96" oninput="scheduleBudget()">
            </div>
            <div class="field">
              <label>RAM Margin (GiB)</label>
              <input type="number" id="cfgRamMargin" min="4" oninput="scheduleBudget()">
            </div>
            <div class="field">
              <label>Layers (40=full)</label>
              <input type="number" id="cfgLayers" min="1" max="40" oninput="scheduleBudget()">
            </div>
          </div>
          <div class="row3">
            <label class="chk"><input type="checkbox" id="cfgPreloadEngram" onchange="scheduleBudget()"> Preload Engram RAM</label>
            <label class="chk"><input type="checkbox" id="cfgMmapExp" onchange="scheduleBudget()"> Mmap Experts</label>
            <label class="chk"><input type="checkbox" id="cfgRamSkip" onchange="scheduleBudget()"> Skip Engram (debug)</label>
          </div>
          <div class="row3">
            <label class="chk"><input type="checkbox" id="cfgCpuColdMoe" onchange="scheduleBudget()"> Shared AVX-512 Cold MoE</label>
            <div class="field">
              <label>LRU Admit Hits (TinyLFU)</label>
              <input type="number" id="cfgLruAdmit" min="1" max="16" oninput="scheduleBudget()">
            </div>
            <div class="field">
              <label>Maya --ram-skip-w (0=lossless, 0.10=fast)</label>
              <input type="number" id="cfgRamSkipW" step="0.02" min="0" max="0.5" oninput="scheduleBudget()">
            </div>
          </div>
        </div>

        <div class="card">
          <h3><span>Speculative Decoding &amp; Refusal Ablation</span></h3>
          <div class="row3">
            <label class="chk"><input type="checkbox" id="cfgDspark" onchange="scheduleBudget()"> DSpark (mtp.0..2 M=6)</label>
            <label class="chk"><input type="checkbox" id="cfgPromptLookup" onchange="scheduleBudget()"> Prompt Lookup N-gram</label>
            <div class="field">
              <label>DSpark Conf (0..1)</label>
              <input type="number" id="cfgDsparkConf" step="0.05" min="0" max="1" oninput="scheduleBudget()">
            </div>
          </div>
          <div class="field">
            <label>Ablation GGUF Control Vector Path (--ablate)</label>
            <input type="text" id="cfgAblatePath" placeholder="/path/to/refusal-direction.gguf" oninput="scheduleBudget()">
          </div>
          <div class="row2">
            <div class="field">
              <label>Ablate Scale</label>
              <input type="number" id="cfgAblateScale" step="0.1" oninput="scheduleBudget()">
            </div>
            <label class="chk" style="margin-top:18px"><input type="checkbox" id="cfgAblateDef" onchange="scheduleBudget()"> Ablate Enabled by Default</label>
          </div>
        </div>

        <div class="card">
          <h3><span>Server CLI Equivalent</span></h3>
          <div id="cliPreview" class="cli-box"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: TELEMETRY -->
  <section id="view-telemetry" class="view">
    <div class="scroll-page">
      <div class="grid4" id="kpiCards"></div>
      <div class="grid4" id="gpuCards"></div>
      <div class="card">
        <h3><span>Engine &amp; Host RAM State</span><span id="telUptime" class="badge">--</span></h3>
        <div id="telDetails" class="mono" style="font-size:12px;line-height:1.8;color:var(--muted)"></div>
      </div>
    </div>
  </section>
</main>

<script>
let historyMsgs = [];
let activeAbort = null;
let serverCfg = null;
let budgetTimer = null;
let currentTab = 'chat';

function authHeaders() {
  const k = document.getElementById('apiKeyInput').value.trim();
  const h = { 'Content-Type': 'application/json' };
  if (k) h['Authorization'] = 'Bearer ' + k;
  return h;
}

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('view-' + tab).classList.add('active');
  const idx = tab === 'chat' ? 0 : (tab === 'config' ? 1 : 2);
  document.querySelectorAll('.tab-btn')[idx].classList.add('active');
  if (tab === 'telemetry') refreshMetrics();
  if (tab === 'config') scheduleBudget();
}

function newChat() {
  historyMsgs = [];
  document.getElementById('messages').innerHTML = '';
}

function setCtx(n) {
  document.getElementById('cfgMaxCtx').value = n;
  scheduleBudget();
}

function appendBubble(role, text) {
  const box = document.getElementById('messages');
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  const head = document.createElement('div');
  head.className = 'msg-head';
  head.innerHTML = `<span>${role.toUpperCase()}</span><span>${new Date().toLocaleTimeString()}</span>`;
  div.appendChild(head);
  const body = document.createElement('div');
  body.className = 'msg-body';
  body.textContent = text;
  div.appendChild(body);
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

function stopChat() {
  if (activeAbort) {
    activeAbort.abort();
    activeAbort = null;
  }
}

async function sendChat() {
  const inp = document.getElementById('promptInput');
  const text = inp.value.trim();
  if (!text || activeAbort) return;
  inp.value = '';
  historyMsgs.push({ role: 'user', content: text });
  appendBubble('user', text);

  const msgsPayload = [];
  const sys = document.getElementById('sysPrompt').value.trim();
  if (sys) msgsPayload.push({ role: 'system', content: sys });
  historyMsgs.forEach(m => msgsPayload.push(m));

  const body = {
    model: 'DeepSeek-V4.1-Flash-1214',
    messages: msgsPayload,
    stream: true,
    temperature: parseFloat(document.getElementById('chatTemp').value) || 0.0,
    max_tokens: parseInt(document.getElementById('chatMaxTok').value, 10) || 512,
    top_p: parseFloat(document.getElementById('chatTopP').value) || 1.0,
    top_k: parseInt(document.getElementById('chatTopK').value, 10) || 0,
    min_p: parseFloat(document.getElementById('chatMinP').value) || 0.0,
    repetition_penalty: parseFloat(document.getElementById('chatRepPen').value) || 1.0,
    reasoning_effort: document.getElementById('chatReasoning').value,
    slot_id: parseInt(document.getElementById('slotSelect').value, 10) || 0,
  };
  const seedVal = document.getElementById('chatSeed').value.trim();
  if (seedVal !== '') body.seed = parseInt(seedVal, 10);
  const abMode = document.getElementById('chatAblate').value;
  if (abMode === 'on') body.ablate = true;
  if (abMode === 'off') body.ablate = false;
  const abSc = parseFloat(document.getElementById('chatAblateScale').value);
  if (!isNaN(abSc)) body.ablate_scale = abSc;
  const dsMode = document.getElementById('chatDspark').value;
  if (dsMode === 'on') body.dspark = true;
  if (dsMode === 'off') body.dspark = false;
  const brainName = (document.getElementById('brainNameInput').value || document.getElementById('brainSelect').value || '').trim();
  if (brainName) body.brain = brainName;
  if (document.getElementById('chatStateful').checked) body.stateful = true;
  if (document.getElementById('chatPersist').checked) body.persist = true;

  const box = document.getElementById('messages');
  const div = document.createElement('div');
  div.className = 'msg assistant';
  const head = document.createElement('div');
  head.className = 'msg-head';
  head.innerHTML = `<span>ASSISTANT · Slot ${body.slot_id}</span><span>streaming...</span>`;
  div.appendChild(head);

  const thinkEl = document.createElement('details');
  thinkEl.className = 'think-box';
  thinkEl.style.display = 'none';
  thinkEl.open = true;
  const thinkSum = document.createElement('summary');
  thinkSum.textContent = 'Thinking...';
  const thinkBody = document.createElement('div');
  thinkBody.className = 'think-body';
  thinkEl.appendChild(thinkSum);
  thinkEl.appendChild(thinkBody);
  div.appendChild(thinkEl);

  const contentEl = document.createElement('div');
  contentEl.className = 'msg-body';
  div.appendChild(contentEl);

  const statsEl = document.createElement('div');
  statsEl.className = 'msg-stats';
  div.appendChild(statsEl);
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;

  document.getElementById('sendBtn').disabled = true;
  document.getElementById('stopBtn').disabled = false;
  document.getElementById('statusDot').className = 'dot busy';

  activeAbort = new AbortController();
  let fullContent = '';
  let fullThink = '';
  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: authHeaders(),
      body: JSON.stringify(body),
      signal: activeAbort.signal,
    });
    if (!resp.ok) {
      const errTxt = await resp.text();
      contentEl.textContent = 'HTTP ' + resp.status + ': ' + errTxt;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (payload === '[DONE]') continue;
        try {
          const obj = JSON.parse(payload);
          const ch = obj.choices && obj.choices[0];
          if (ch && ch.delta) {
            if (ch.delta.reasoning_content) {
              thinkEl.style.display = 'block';
              fullThink += ch.delta.reasoning_content;
              thinkBody.textContent = fullThink;
            }
            if (ch.delta.content) {
              if (fullThink && thinkEl.open) {
                thinkEl.open = false;
                thinkSum.textContent = 'Thought (' + fullThink.length + ' chars) — click to toggle';
              }
              fullContent += ch.delta.content;
              contentEl.textContent = fullContent;
            }
          }
          if (obj.timings) {
            const t = obj.timings;
            head.lastChild.textContent = (t.decode_tok_s || 0).toFixed(1) + ' tok/s';
            statsEl.innerHTML =
              `<span>decode: <b>${(t.decode_tok_s||0).toFixed(2)} tok/s</b></span>` +
              `<span>prefill: ${(t.prefill_tok_s||0).toFixed(1)} tok/s</span>` +
              `<span>TTFT: ${(t.ttft_ms||0).toFixed(0)} ms</span>` +
              `<span>DSpark: ${(t.dspark_avg_accept||0).toFixed(2)} tok/step</span>` +
              `<span>GPU Hit: ${((t.gpu_hit_rate!=null?t.gpu_hit_rate:(t.lru_hit_rate||0))*100).toFixed(1)}%</span>` +
              `<span>CPU Cold: ${((t.cpu_offload_rate||0)*100).toFixed(1)}% (${(t.avg_cold_experts_per_layer||0).toFixed(1)}/L)</span>` +
              `<span>ablate: ${t.ablate_active ? 'ON' : 'OFF'}</span>`;
          }
        } catch (_) {}
      }
      box.scrollTop = box.scrollHeight;
    }
    if (fullContent) historyMsgs.push({ role: 'assistant', content: fullContent });
    if (body.brain || body.persist) refreshBrains();
  } catch (e) {
    if (e.name === 'AbortError') {
      statsEl.textContent = 'Stopped by user.';
    } else {
      contentEl.textContent += '\n[Error: ' + e.message + ']';
    }
  } finally {
    activeAbort = null;
    document.getElementById('sendBtn').disabled = false;
    document.getElementById('stopBtn').disabled = true;
    document.getElementById('statusDot').className = 'dot';
  }
}

function readConfigForm() {
  const gpus = document.getElementById('cfgGpus').value.split(',').map(s => parseInt(s.trim(), 10)).filter(n => !isNaN(n));
  const esRaw = document.getElementById('cfgExpertSlots').value.trim();
  const es = esRaw.toLowerCase() === 'auto' ? 'auto' : (parseInt(esRaw, 10) || 'auto');
  const yarnRaw = document.getElementById('cfgYarn').value.trim();
  return {
    model_dir: document.getElementById('cfgModelDir').value.trim(),
    brain_dir: document.getElementById('cfgBrainDir').value.trim(),
    gpus: gpus.length ? gpus : [0, 1, 2, 3],
    num_layers: parseInt(document.getElementById('cfgLayers').value, 10) || 40,
    parallel: parseInt(document.getElementById('cfgParallel').value, 10) || 1,
    kv_shadow_ram_gib: Math.max(0, parseInt(document.getElementById('cfgKvShadowRam').value, 10) || 0),
    max_context: parseInt(document.getElementById('cfgMaxCtx').value, 10) || 32768,
    yarn_factor: yarnRaw ? parseFloat(yarnRaw) : null,
    kv_mode: document.getElementById('cfgKvMode').value,
    kv_format: document.getElementById('cfgKvFmt').value,
    expert_slots: es,
    vram_reserve_mib: parseInt(document.getElementById('cfgVramRes').value, 10) || 1536,
    prewarm_per_layer: parseInt(document.getElementById('cfgPrewarm').value, 10) || 0,
    preload_engram: document.getElementById('cfgPreloadEngram').checked,
    mmap_experts: document.getElementById('cfgMmapExp').checked,
    ram_margin_gb: parseInt(document.getElementById('cfgRamMargin').value, 10) || 40,
    ram_skip_engram: document.getElementById('cfgRamSkip').checked,
    cpu_cold_moe: document.getElementById('cfgCpuColdMoe').checked,
    lru_admit_hits: parseInt(document.getElementById('cfgLruAdmit').value, 10) || 3,
    ram_skip_w: parseFloat(document.getElementById('cfgRamSkipW').value) || 0.0,
    use_dspark: document.getElementById('cfgDspark').checked,
    dspark_conf: parseFloat(document.getElementById('cfgDsparkConf').value) || 0.0,
    prompt_lookup: document.getElementById('cfgPromptLookup').checked,
    prefill_chunk: parseInt(document.getElementById('cfgPrefillChunk').value, 10) || 64,
    fast_prefill: document.getElementById('cfgFastPrefill').checked,
    dsa_recency_eps: parseFloat(document.getElementById('cfgDsaRecencyEps').value) || 0.0,
    dsa_head_filter: parseInt(document.getElementById('cfgDsaHeadFilter').value, 10) || 0,
    ablate_path: document.getElementById('cfgAblatePath').value.trim() || null,
    ablate_scale: parseFloat(document.getElementById('cfgAblateScale').value) || 1.0,
    ablate_default: document.getElementById('cfgAblateDef').checked,
    default_reasoning_effort: document.getElementById('cfgReasoning').value,
  };
}

function populateConfigForm(c) {
  serverCfg = c;
  document.getElementById('cfgModelDir').value = c.model_dir || '';
  document.getElementById('cfgBrainDir').value = c.brain_dir || '';
  document.getElementById('cfgGpus').value = (c.gpus || [0,1,2,3]).join(',');
  document.getElementById('cfgLayers').value = c.num_layers || 40;
  document.getElementById('cfgParallel').value = c.parallel || 1;
  document.getElementById('cfgKvShadowRam').value = c.kv_shadow_ram_gib != null ? c.kv_shadow_ram_gib : 8;
  document.getElementById('cfgMaxCtx').value = c.max_context || 32768;
  document.getElementById('cfgYarn').value = c.yarn_factor != null ? c.yarn_factor : '';
  document.getElementById('cfgKvMode').value = c.kv_mode || 'resident';
  document.getElementById('cfgKvFmt').value = c.kv_format || 'fp16';
  document.getElementById('cfgExpertSlots').value = c.expert_slots === 'auto' ? 'auto' : String(c.expert_slots);
  document.getElementById('cfgVramRes').value = c.vram_reserve_mib || 1536;
  document.getElementById('cfgPrewarm').value = c.prewarm_per_layer || 0;
  document.getElementById('cfgPreloadEngram').checked = !!c.preload_engram;
  document.getElementById('cfgMmapExp').checked = c.mmap_experts !== false;
  document.getElementById('cfgRamMargin').value = c.ram_margin_gb || 40;
  document.getElementById('cfgRamSkip').checked = !!c.ram_skip_engram;
  document.getElementById('cfgCpuColdMoe').checked = c.cpu_cold_moe !== false;
  document.getElementById('cfgLruAdmit').value = c.lru_admit_hits != null ? c.lru_admit_hits : 3;
  document.getElementById('cfgRamSkipW').value = c.ram_skip_w != null ? c.ram_skip_w : 0.0;
  document.getElementById('cfgDspark').checked = c.use_dspark !== false;
  document.getElementById('cfgDsparkConf').value = c.dspark_conf || 0.0;
  document.getElementById('cfgPromptLookup').checked = !!c.prompt_lookup;
  document.getElementById('cfgPrefillChunk').value = c.prefill_chunk || 64;
  document.getElementById('cfgFastPrefill').checked = c.fast_prefill !== false;
  document.getElementById('cfgDsaRecencyEps').value = c.dsa_recency_eps != null ? c.dsa_recency_eps : 0.0;
  document.getElementById('cfgDsaHeadFilter').value = c.dsa_head_filter != null ? c.dsa_head_filter : 0;
  document.getElementById('cfgAblatePath').value = c.ablate_path || '';
  document.getElementById('cfgAblateScale').value = c.ablate_scale != null ? c.ablate_scale : 1.0;
  document.getElementById('cfgAblateDef').checked = !!c.ablate_default;
  document.getElementById('cfgReasoning').value = c.default_reasoning_effort || 'none';
  document.getElementById('chatReasoning').value = c.default_reasoning_effort || 'none';
  document.getElementById('chatAblateScale').value = c.ablate_scale != null ? c.ablate_scale : 1.0;

  const sel = document.getElementById('slotSelect');
  sel.innerHTML = '';
  for (let i = 0; i < (c.parallel || 1); i++) {
    const o = document.createElement('option');
    o.value = i;
    o.textContent = 'Slot ' + i;
    sel.appendChild(o);
  }
  document.getElementById('hdrKv').textContent = `KV: ${c.kv_mode}/${c.kv_format} · ${(c.max_context/1024).toFixed(0)}K`;
  const abB = document.getElementById('hdrAblate');
  if (c.ablate_path) {
    abB.style.display = 'inline-block';
    abB.textContent = 'Ablate: ' + (c.ablate_default ? 'ON' : 'loaded');
  } else {
    abB.style.display = 'none';
  }
  updateCliPreview(c);
}

function updateCliPreview(c) {
  const parts = ['dyalith --serve', `--gpus ${c.gpus.join(',')}`, `--parallel ${c.parallel}`,
    `--max-context ${c.max_context}`, c.kv_mode === 'streaming' ? '--kv-streaming' : '--kv-resident',
    `--kv-format ${c.kv_format}`, `--expert-slots ${c.expert_slots}`, `--vram-reserve-mib ${c.vram_reserve_mib}`];
  if (c.yarn_factor != null) parts.push(`--yarn-factor ${c.yarn_factor}`);
  if (c.use_dspark) parts.push('--dspark'); else parts.push('--no-dspark');
  if (c.dspark_conf > 0) parts.push(`--dspark-conf ${c.dspark_conf}`);
  if (c.prompt_lookup) parts.push('--prompt-lookup');
  if (c.preload_engram) parts.push('--preload-engram');
  if (c.mmap_experts) parts.push('--mmap-experts'); else parts.push('--no-mmap-experts');
  if (c.ram_skip_engram) parts.push('--ram-skip');
  if (!c.cpu_cold_moe) parts.push('--no-cpu-cold-moe');
  if (c.lru_admit_hits != null && c.lru_admit_hits !== 3) parts.push(`--lru-admit-hits ${c.lru_admit_hits}`);
  if (c.ram_skip_w > 0) parts.push(`--ram-skip-w ${c.ram_skip_w}`);
  if (c.ablate_path) {
    parts.push(`--ablate ${c.ablate_path}`, `--ablate-scale ${c.ablate_scale}`);
    if (c.ablate_default) parts.push('--ablate-default');
  }
  if (c.default_reasoning_effort !== 'none') parts.push(`--reasoning-effort ${c.default_reasoning_effort}`);
  if (c.brain_dir) parts.push(`--brain-dir ${c.brain_dir}`);
  if (c.dsa_recency_eps > 0) parts.push(`--dsa-recency-eps ${c.dsa_recency_eps}`);
  if (c.dsa_head_filter > 0) parts.push(`--dsa-head-filter ${c.dsa_head_filter}`);
  if (c.kv_shadow_ram_gib != null && c.kv_shadow_ram_gib !== 8) parts.push(`--kv-shadow-ram-gib ${c.kv_shadow_ram_gib}`);
  document.getElementById('cliPreview').textContent = parts.join(' ');
}

function scheduleBudget() {
  clearTimeout(budgetTimer);
  budgetTimer = setTimeout(fetchBudget, 120);
}

async function fetchBudget() {
  const c = readConfigForm();
  updateCliPreview(c);
  try {
    const r = await fetch('/api/budget', { method: 'POST', headers: authHeaders(), body: JSON.stringify(c) });
    if (!r.ok) return;
    const b = await r.json();
    const tot = b.gpu_vram_mib_each || 32768;
    const pct = x => Math.min(100, (x / tot) * 100).toFixed(1) + '%';
    document.getElementById('vramBar').innerHTML =
      `<div class="bar-seg" style="width:${pct(b.static_arena_mib_per_gpu)};background:#38bdf8" title="Static Arena"></div>` +
      `<div class="bar-seg" style="width:${pct(b.kv_vram_mib_per_gpu)};background:#a78bfa" title="KV Cache"></div>` +
      `<div class="bar-seg" style="width:${pct(b.expert_pool_vram_mib_per_gpu)};background:#10b981" title="Expert Pool"></div>` +
      `<div class="bar-seg" style="width:${pct(b.vram_reserve_mib)};background:#475569" title="Reserve"></div>`;
    document.getElementById('vramSummary').textContent =
      `${b.total_vram_used_mib_per_gpu} MiB used + ${b.vram_reserve_mib} MiB reserve / ${tot} MiB | Auto slots = ${b.resolved_expert_slots_per_gpu}/GPU (${b.total_expert_slots_all_gpus} total)`;
    document.getElementById('vramLegend').innerHTML =
      `<span><i class="sw" style="background:#38bdf8"></i>Static ${b.static_arena_mib_per_gpu} MiB</span>` +
      `<span><i class="sw" style="background:#a78bfa"></i>KV ${b.kv_vram_mib_per_gpu} MiB</span>` +
      `<span><i class="sw" style="background:#10b981"></i>Experts ${b.expert_pool_vram_mib_per_gpu} MiB (${b.resolved_expert_slots_per_gpu} slots)</span>` +
      `<span><i class="sw" style="background:#475569"></i>Reserve ${b.vram_reserve_mib} MiB</span>`;

    const rtot = b.host_ram_total_gib || 629;
    const kvRamG = (b.kv_ram_mib_total || 0) / 1024;
    const engG = Math.max(0, b.host_ram_needed_gib - kvRamG - 12);
    const rpct = x => Math.min(100, (x / rtot) * 100).toFixed(1) + '%';
    document.getElementById('ramBar').innerHTML =
      `<div class="bar-seg" style="width:${rpct(engG)};background:#f59e0b" title="Engram RAM"></div>` +
      `<div class="bar-seg" style="width:${rpct(kvRamG)};background:#a78bfa" title="KV RAM Archive"></div>` +
      `<div class="bar-seg" style="width:${rpct(12)};background:#38bdf8" title="Runtime"></div>`;
    document.getElementById('ramSummary').textContent =
      `${b.host_ram_needed_gib.toFixed(1)} GiB needed / ${rtot.toFixed(0)} GiB total (${b.host_ram_available_gib.toFixed(0)} GiB avail)`;
    document.getElementById('ramLegend').innerHTML =
      `<span><i class="sw" style="background:#f59e0b"></i>Engram ${engG.toFixed(1)} GiB</span>` +
      `<span><i class="sw" style="background:#a78bfa"></i>KV Archive ${kvRamG.toFixed(2)} GiB</span>` +
      `<span><i class="sw" style="background:#38bdf8"></i>Runtime 12 GiB</span>`;

    const st = document.getElementById('budgetStatus');
    st.textContent = (b.vram_ok && b.ram_ok) ? 'FITS 4× VOLTA' : 'BUDGET WARNING';
    st.className = 'badge ' + ((b.vram_ok && b.ram_ok) ? 'green' : 'amber');
    document.getElementById('yarnBadge').textContent = `YaRN ${b.effective_yarn_factor.toFixed(1)}×` + (b.exceeds_native_1m ? ' (>1M!)' : '');
    document.getElementById('yarnBadge').className = 'badge ' + (b.exceeds_native_1m ? 'amber' : 'cyan');
    const wb = document.getElementById('budgetWarnings');
    const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    wb.innerHTML = (b.warnings || []).map(w => `<div class="warn-box">${esc(w)}</div>`).join('');
  } catch (_) {}
}

async function applyAndReload() {
  const btn = document.getElementById('reloadBtn');
  const msg = document.getElementById('reloadMsg');
  btn.disabled = true;
  msg.textContent = 'Reloading 4× Dyalith engine...';
  try {
    const r = await fetch('/api/reload', { method: 'POST', headers: authHeaders(), body: JSON.stringify(readConfigForm()) });
    const d = await r.json();
    if (!r.ok) {
      msg.textContent = 'Error: ' + (d.error || r.status);
    } else {
      populateConfigForm(d.config);
      msg.textContent = 'Engine reloaded cleanly!';
      fetchBudget();
    }
  } catch (e) {
    msg.textContent = 'Failed: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

function exportPreset() {
  const blob = new Blob([JSON.stringify(readConfigForm(), null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'dyalith-preset.json';
  a.click();
}

function importPreset(ev) {
  const f = ev.target.files[0];
  if (!f) return;
  const fr = new FileReader();
  fr.onload = () => {
    try {
      const obj = JSON.parse(fr.result);
      populateConfigForm(Object.assign({}, serverCfg || {}, obj));
      scheduleBudget();
    } catch (e) { alert('Invalid JSON: ' + e.message); }
  };
  fr.readAsText(f);
}

async function refreshMetrics() {
  try {
    const r = await fetch('/api/metrics', { headers: authHeaders() });
    if (!r.ok) return;
    const m = await r.json();
    document.getElementById('kpiCards').innerHTML = `
      <div class="card"><div class="kpi-sub">LAST DECODE SPEED</div><div class="kpi">${m.last_decode_tok_s.toFixed(2)} tok/s</div><div class="kpi-sub">Prefill ${m.last_prefill_tok_s.toFixed(1)} tok/s · TTFT ${m.last_ttft_ms.toFixed(0)} ms</div></div>
      <div class="card"><div class="kpi-sub">DSPARK SPECULATION</div><div class="kpi">${m.last_dspark_avg_accept.toFixed(2)} tok/step</div><div class="kpi-sub">Max 6.0 · Total tokens ${m.total_tokens_generated}</div></div>
      <div class="card"><div class="kpi-sub">EXPERT VRAM SLRU (HONEST)</div><div class="kpi">${(m.lru_hit_rate*100).toFixed(1)}%</div><div class="kpi-sub">${m.lru_resident}/${m.lru_capacity} slots · CPU ${((m.cpu_offload_rate||0)*100).toFixed(1)}% · ${m.numa_hugepage_experts?'NUMA-2MiB':'mmap'}</div></div>
      <div class="card"><div class="kpi-sub">HOST RAM &amp; ENGRAM</div><div class="kpi">${m.engram_ram_gib.toFixed(1)} GiB</div><div class="kpi-sub">Avail ${m.host_ram_available_gib.toFixed(0)} / ${m.host_ram_total_gib.toFixed(0)} GiB</div></div>
    `;
    const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    document.getElementById('gpuCards').innerHTML = (m.gpus || []).map(g => {
      const p = Math.min(100, (g.vram_used_mib / (g.vram_total_mib || 32768)) * 100).toFixed(1);
      const eccClass = g.ecc_uncorrected === 0 ? 'green' : 'amber';
      return `<div class="card">
        <h3><span>GPU ${g.index} · ${esc(g.name)}</span><span class="badge ${eccClass}">ECC: ${g.ecc_uncorrected}</span></h3>
        <div class="bar-wrap"><div class="bar-seg" style="width:${p}%;background:#10b981"></div></div>
        <div class="mono" style="font-size:12px;display:flex;justify-content:space-between;color:var(--muted)">
          <span>${g.vram_used_mib} / ${g.vram_total_mib} MiB</span>
          <span>${g.temp_c}°C · ${g.power_w.toFixed(0)}/${g.power_limit_w.toFixed(0)}W · ${g.util_pct}%</span>
        </div>
      </div>`;
    }).join('');
    document.getElementById('telUptime').textContent = `Uptime ${m.uptime_sec.toFixed(0)}s · Active ${m.active_requests}`;
    document.getElementById('telDetails').innerHTML =
      `Context: <b>${m.max_context.toLocaleString()}</b> (native ${m.native_max_context.toLocaleString()}, YaRN ${m.effective_yarn_factor.toFixed(2)}×) | ` +
      `KV: <b>${esc(m.kv_mode)}/${esc(m.kv_format)}</b> | Parallel slots: <b>${m.parallel_slots}</b> (${esc(JSON.stringify(m.slot_positions))}) | ` +
      `Ablate: <b>${m.ablate_loaded ? esc(m.ablate_name || 'loaded') : 'none'}</b> | CUDA libs: <b>ZERO</b>`;
  } catch (_) {}
}

async function refreshBrains() {
  try {
    const r = await fetch('/v1/brains', { headers: authHeaders() });
    if (!r.ok) return;
    const d = await r.json();
    const sel = document.getElementById('brainSelect');
    const prev = sel.value;
    sel.innerHTML = '<option value="">(none / ephemeral)</option>';
    (d.brains || []).forEach(b => {
      const o = document.createElement('option');
      o.value = b.name;
      const mb = (b.bytes / (1024 * 1024)).toFixed(1);
      const tag = b.compatible ? '' : ' [incompatible]';
      const loaded = b.loaded_slot != null ? ` [slot ${b.loaded_slot}]` : '';
      o.textContent = `${b.name} (${b.pos} tok · ${mb} MiB${loaded}${tag})`;
      sel.appendChild(o);
    });
    if (prev) sel.value = prev;
    const sid = parseInt(document.getElementById('slotSelect').value, 10) || 0;
    const slotInfo = (d.slots || []).find(s => s.slot_id === sid);
    document.getElementById('brainStatus').textContent =
      slotInfo && slotInfo.brain ? `${slotInfo.brain} (${slotInfo.pos}t)` : (slotInfo && slotInfo.pos ? `slot ${sid} (${slotInfo.pos}t)` : 'ephemeral');
  } catch (_) {}
}

function onBrainSelectChange() {
  const v = document.getElementById('brainSelect').value;
  document.getElementById('brainNameInput').value = v;
}

async function brainAction(act) {
  const name = (document.getElementById('brainNameInput').value || document.getElementById('brainSelect').value || '').trim();
  const slot_id = parseInt(document.getElementById('slotSelect').value, 10) || 0;
  const st = document.getElementById('brainStatus');
  if ((act === 'load' || act === 'save') && !name) {
    st.textContent = 'enter name!';
    return;
  }
  st.textContent = act + '...';
  try {
    const payload = { slot_id };
    if (name) payload.name = name;
    const r = await fetch('/v1/brains/' + act, { method: 'POST', headers: authHeaders(), body: JSON.stringify(payload) });
    const d = await r.json();
    if (!r.ok) {
      st.textContent = (d.error && d.error.message) ? d.error.message.slice(0, 36) : ('HTTP ' + r.status);
    } else {
      if (act === 'reset') {
        historyMsgs = [];
        document.getElementById('messages').innerHTML = '';
      }
      st.textContent = act + ' OK';
      await refreshBrains();
    }
  } catch (e) {
    st.textContent = 'err: ' + e.message;
  }
}

async function boot() {
  const savedKey = localStorage.getItem('dyalith_api_key') || localStorage.getItem('volta_api_key');
  if (savedKey) document.getElementById('apiKeyInput').value = savedKey;
  try {
    const r = await fetch('/api/config', { headers: authHeaders() });
    if (r.ok) {
      const c = await r.json();
      populateConfigForm(c);
      fetchBudget();
    }
  } catch (_) {}
  refreshBrains();
  setInterval(() => { if (currentTab === 'telemetry') refreshMetrics(); }, 1500);
}
boot();
</script>
</body>
</html>
"##;
