from __future__ import annotations

from bisect import bisect_right
import json
from typing import Any, Sequence

import numpy as np
import pandas as pd
try:
    import streamlit as st
except ImportError:  # pragma: no cover - Vercel FastAPI serverless runtime
    st = None  # type: ignore[assignment]

from config.settings import THEME
from src.strategy.indicators import enrich_market_data


def _prepare_enriched_and_payload(
    df_candles: pd.DataFrame,
    trade: dict[str, Any] | None = None,
    price_decimals: int = 2,
    warmup_bars: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Enrich candles once and build causal JSON payload for the TradingView-style canvas."""
    if df_candles.empty:
        raise ValueError("Cannot prepare replay payload for empty candle dataframe.")

    ordered = df_candles.sort_values("timestamp").reset_index(drop=True)
    enriched = enrich_market_data(ordered)
    close_series = enriched["close"].astype(float)
    enriched["sma_20"] = close_series.rolling(20, min_periods=20).mean()
    enriched["sma_80"] = close_series.rolling(80, min_periods=80).mean()

    if warmup_bars > 0 and warmup_bars < len(enriched):
        enriched = enriched.iloc[warmup_bars:].reset_index(drop=True)

    def _opt_float(val: Any) -> float | None:
        if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
            return None
        return float(val)

    candles: list[dict[str, Any]] = []
    ts_list: list[pd.Timestamp] = []
    for _, row in enriched.iterrows():
        ts = pd.Timestamp(row["timestamp"])
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        ts_list.append(ts)
        candles.append(
            {
                "t": ts.strftime("%Y-%m-%d %H:%M"),
                "ts": int(ts.timestamp()),
                "o": float(row["open"]),
                "h": float(row["high"]),
                "l": float(row["low"]),
                "c": float(row["close"]),
                "v": float(row.get("volume", 0.0)),
                "sess": str(row.get("primary_session", "")),
                "pdh": _opt_float(row.get("pdh")),
                "pdl": _opt_float(row.get("pdl")),
                "sma20": _opt_float(row.get("sma_20")),
                "sma80": _opt_float(row.get("sma_80")),
                "sup": _opt_float(row.get("sr_support")),
                "res": _opt_float(row.get("sr_resistance")),
                "bos_b": bool(row.get("bos_bull", False)),
                "bos_s": bool(row.get("bos_bear", False)),
                "choch_b": bool(row.get("choch_bull", False)),
                "choch_s": bool(row.get("choch_bear", False)),
                "sw_b": bool(row.get("sweep_pdl_bull", False) or row.get("sweep_swing_low_bull", False)),
                "sw_s": bool(row.get("sweep_pdh_bear", False) or row.get("sweep_swing_high_bear", False)),
                "bob_l": _opt_float(row.get("bull_ob_low")),
                "bob_h": _opt_float(row.get("bull_ob_high")),
                "sob_l": _opt_float(row.get("bear_ob_low")),
                "sob_h": _opt_float(row.get("bear_ob_high")),
                "bfvg_l": _opt_float(row.get("bull_fvg_low")),
                "bfvg_h": _opt_float(row.get("bull_fvg_high")),
            }
        )

    trade_payload: dict[str, Any] | None = None
    if trade is not None and ts_list:
        ts_ns = pd.DatetimeIndex(ts_list).as_unit("ns").asi8

        def _to_utc_ns(val: Any) -> int:
            t = pd.Timestamp(val)
            t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
            return int(t.as_unit("ns").value)

        ent_ns = _to_utc_ns(trade["entry_time_utc"])
        ex_ns = _to_utc_ns(trade["exit_time_utc"])
        ent_idx = int(np.clip(np.searchsorted(ts_ns, ent_ns, side="left"), 0, len(candles) - 1))
        ex_idx = int(np.clip(np.searchsorted(ts_ns, ex_ns, side="left"), ent_idx, len(candles) - 1))
        trade_payload = {
            "direction": str(trade["direction"]).lower(),
            "entry_idx": ent_idx,
            "exit_idx": ex_idx,
            "entry_price": float(trade["entry_price"]),
            "exit_price": float(trade["exit_price"]),
            "stop_loss": _opt_float(trade.get("stop_loss")),
            "take_profit": _opt_float(trade.get("take_profit")),
            "net_pnl_usd": float(trade.get("net_pnl_usd", 0.0)),
            "r_multiple": _opt_float(trade.get("r_multiple")),
            "lots": float(trade.get("position_size_lots", 0.0)),
        }

    payload = {
        "candles": candles,
        "trade": trade_payload,
        "decimals": int(price_decimals),
        "theme": THEME,
    }
    return enriched, payload


def resolve_replay_index_for_timestamp(candle_timestamps: Sequence[int], replay_ts: int) -> int:
    """Map a global Unix timestamp to the latest candle opening at or before replay_ts."""
    if not candle_timestamps:
        raise ValueError("Cannot resolve replay index for empty candle timestamps.")
    pos = bisect_right(candle_timestamps, int(replay_ts)) - 1
    return max(0, min(len(candle_timestamps) - 1, pos))


def prepare_tv_replay_payload(
    df_candles: pd.DataFrame,
    trade: dict[str, Any] | None = None,
    price_decimals: int = 2,
    warmup_bars: int = 0,
) -> dict[str, Any]:
    """Prepare causal OHLCV + SMC + SMA 20/80 + trade marker payload for the TradingView-style replay canvas."""
    _, payload = _prepare_enriched_and_payload(
        df_candles,
        trade=trade,
        price_decimals=price_decimals,
        warmup_bars=warmup_bars,
    )
    return payload


def render_tv_chart_replay(
    df_candles: pd.DataFrame,
    symbol: str,
    timeframe: str,
    trade: dict[str, Any] | None = None,
    price_decimals: int = 2,
    show_smc: bool = True,
    show_sessions: bool = True,
    show_pdh_pdl: bool = True,
    show_sma: bool = True,
    warmup_bars: int = 0,
    start_pre_entry: bool = True,
    replay_context_key: str | None = None,
    height: int = 630,
) -> pd.DataFrame:
    """Render an interactive TradingView-style Chart Replay widget inside Streamlit."""
    enriched, payload = _prepare_enriched_and_payload(
        df_candles,
        trade=trade,
        price_decimals=price_decimals,
        warmup_bars=warmup_bars,
    )
    payload["symbol"] = symbol
    payload["timeframe"] = timeframe.upper()
    payload["context_key"] = replay_context_key or f"{symbol.upper()}_{'trade' if trade else 'free'}"
    payload["opts"] = {
        "smc": bool(show_smc),
        "sessions": bool(show_sessions),
        "pdh_pdl": bool(show_pdh_pdl),
        "sma": bool(show_sma),
        "start_pre_entry": bool(start_pre_entry),
    }

    data_json = json.dumps(payload)
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; user-select: none; }}
  body {{
    margin: 0; padding: 0;
    background: #1E2028; color: #FFFFFF;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overflow: hidden;
  }}
  .tv-shell {{
    border: 1px solid #454753;
    border-radius: 8px;
    background: #1E2028;
    display: flex;
    flex-direction: column;
    height: {height - 4}px;
  }}
  .tv-toolbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding: 8px 12px;
    background: #2C2E39;
    border-bottom: 1px solid #454753;
  }}
  .tv-title {{
    display: flex; align-items: center; gap: 10px;
    font-size: 13px; font-weight: 600;
  }}
  .tv-badge {{
    background: #D8125B; color: #FFFFFF;
    padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 700;
  }}
  .tv-ohlc {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px; color: #B8BAC6;
  }}
  .tv-controls {{
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
  }}
  .tv-btn {{
    background: #454753; color: #FFFFFF; border: 1px solid #565866;
    border-radius: 5px; padding: 5px 10px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: background 0.12s;
  }}
  .tv-btn:hover {{ background: #565866; }}
  .tv-btn.primary {{ background: #D8125B; border-color: #D8125B; }}
  .tv-btn.primary:hover {{ background: #b80e4c; }}
  .tv-btn.active {{ background: #D8125B; border-color: #FFFFFF; }}
  .tv-select {{
    background: #454753; color: #FFFFFF; border: 1px solid #565866;
    border-radius: 5px; padding: 4px 8px; font-size: 12px;
  }}
  .tv-scrubber {{
    display: flex; align-items: center; gap: 10px;
    padding: 6px 12px; background: #262832; border-bottom: 1px solid #3A3C47;
    font-size: 12px; color: #B8BAC6;
  }}
  .tv-scrubber input[type="range"] {{
    flex: 1; accent-color: #D8125B; cursor: pointer;
  }}
  .tv-canvas-wrap {{
    position: relative; flex: 1; width: 100%; overflow: hidden;
  }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: crosshair; }}
  canvas.cut-mode {{ cursor: col-resize; }}
  .tv-status-pill {{
    position: absolute; top: 10px; left: 12px; pointer-events: none;
    background: rgba(44, 46, 57, 0.88); border: 1px solid #454753;
    border-radius: 6px; padding: 5px 10px; font-size: 12px;
  }}
  .tv-hint {{
    font-size: 11px; color: #9DA0AE; padding: 4px 12px; background: #23252E;
    border-top: 1px solid #3A3C47; display: flex; justify-content: space-between;
  }}
</style>
</head>
<body>
<div class="tv-shell" tabindex="0" id="shell">
  <div class="tv-toolbar">
    <div class="tv-title">
      <span class="tv-badge" id="symBadge"></span>
      <span class="tv-ohlc" id="ohlcHud">Hover chart for OHLCV</span>
    </div>
    <div class="tv-controls">
      <button class="tv-btn" id="btnCut" title="Click any candle to jump replay there">✂ Cut Bar</button>
      <button class="tv-btn" id="btnStart" title="Rewind before entry">⏮ Pre-Entry</button>
      <button class="tv-btn" id="btnPrev" title="Step back 1 bar (Left Arrow)">◀</button>
      <button class="tv-btn primary" id="btnPlay" title="Play / Pause (Space)">▶ Play</button>
      <button class="tv-btn" id="btnNext" title="Step forward 1 bar (Right Arrow)">▶</button>
      <button class="tv-btn" id="btnEnd" title="Reveal all bars">⏭ End</button>
      <select class="tv-select" id="speedSel" title="Replay Speed">
        <option value="1400">0.5x</option>
        <option value="750" selected>1x</option>
        <option value="380">2x</option>
        <option value="160">5x</option>
        <option value="75">10x</option>
      </select>
      <button class="tv-btn" id="btnFit" title="Reset zoom & center view">Fit</button>
    </div>
  </div>
  <div class="tv-scrubber">
    <span id="barCounter">Bar 0 / 0</span>
    <input type="range" id="cursorRange" min="1" max="1" value="1" />
    <span id="barTime">--</span>
  </div>
  <div class="tv-canvas-wrap" id="wrap">
    <canvas id="tvCanvas"></canvas>
    <div class="tv-status-pill" id="tradeHud" style="display:none;"></div>
  </div>
  <div class="tv-hint">
    <span>Controls: Drag = Pan · Mouse Wheel = Zoom · Space = Play/Pause · ← / → = Step · ✂ Cut Bar = Click candle to jump</span>
    <span id="cutHint"></span>
  </div>
</div>

<script>
const PAYLOAD = {data_json};
const CANDLES = PAYLOAD.candles;
const TRADE = PAYLOAD.trade;
const DEC = PAYLOAD.decimals;
const OPTS = PAYLOAD.opts;
const N = CANDLES.length;

document.getElementById("symBadge").textContent = PAYLOAD.symbol + " · " + PAYLOAD.timeframe;

const canvas = document.getElementById("tvCanvas");
const ctx = canvas.getContext("2d");
const wrap = document.getElementById("wrap");
const shell = document.getElementById("shell");
const rangeEl = document.getElementById("cursorRange");
const counterEl = document.getElementById("barCounter");
const timeEl = document.getElementById("barTime");
const ohlcHud = document.getElementById("ohlcHud");
const tradeHud = document.getElementById("tradeHud");
const btnPlay = document.getElementById("btnPlay");
const btnCut = document.getElementById("btnCut");
const speedSel = document.getElementById("speedSel");
const cutHint = document.getElementById("cutHint");

rangeEl.min = 1;
rangeEl.max = N;

const STATE_STORE_KEY = "trl_tv_replay_" + (PAYLOAD.context_key || PAYLOAD.symbol);

function readGlobalState() {{
  try {{
    if (window.parent && window.parent !== window && window.parent.__trlReplayState && window.parent.__trlReplayState[STATE_STORE_KEY]) {{
      return window.parent.__trlReplayState[STATE_STORE_KEY];
    }}
  }} catch (e) {{}}
  try {{
    const raw = window.localStorage.getItem(STATE_STORE_KEY);
    return raw ? JSON.parse(raw) : null;
  }} catch (e) {{
    return null;
  }}
}}

function writeGlobalState(st) {{
  try {{
    if (window.parent && window.parent !== window) {{
      window.parent.__trlReplayState = window.parent.__trlReplayState || {{}};
      window.parent.__trlReplayState[STATE_STORE_KEY] = st;
    }}
  }} catch (e) {{}}
  try {{
    window.localStorage.setItem(STATE_STORE_KEY, JSON.stringify(st));
  }} catch (e) {{}}
}}

function findIndexAtOrBeforeTs(ts) {{
  let lo = 0;
  let hi = N - 1;
  let ans = 0;
  while (lo <= hi) {{
    const mid = (lo + hi) >> 1;
    if (CANDLES[mid].ts <= ts) {{
      ans = mid;
      lo = mid + 1;
    }} else {{
      hi = mid - 1;
    }}
  }}
  return ans;
}}

function formatUtcTs(ts) {{
  const d = new Date(ts * 1000);
  return d.toISOString().slice(0, 16).replace("T", " ");
}}

function defaultPreEntryCursor() {{
  if (TRADE && OPTS.start_pre_entry) {{
    return Math.max(5, Math.min(N, TRADE.entry_idx - 4));
  }}
  return N;
}}

const savedState = readGlobalState();
let cursor = defaultPreEntryCursor();
let replayTs = CANDLES[cursor - 1].ts;
let playing = false;
let shouldResumePlay = false;
if (savedState && typeof savedState.ts === "number") {{
  replayTs = savedState.ts;
  cursor = findIndexAtOrBeforeTs(replayTs) + 1;
  if (savedState.speedMs) {{
    speedSel.value = String(savedState.speedMs);
  }}
  shouldResumePlay = Boolean(savedState.playing);
}} else {{
  writeGlobalState({{ ts: replayTs, playing: false, speedMs: speedSel.value }});
}}
let playTimer = null;
let cutMode = false;

// Viewport state (bar index coordinates, continuous)
let barWidth = 10;
let viewRight = Math.max(cursor + 8, 30);
let hoverX = null;
let hoverY = null;
let dragging = false;
let dragStartX = 0;
let dragStartRight = 0;

function fitView() {{
  const rect = wrap.getBoundingClientRect();
  const plotW = Math.max(200, rect.width - 78);
  const visibleBars = Math.min(Math.max(cursor + 10, 28), 110);
  barWidth = Math.max(4, Math.min(28, plotW / visibleBars));
  viewRight = cursor + 6;
  draw();
}}

function setCursor(newCur, autoPan = true, updateAnchorTs = true) {{
  cursor = Math.max(1, Math.min(N, newCur));
  rangeEl.value = cursor;
  const c = CANDLES[cursor - 1];
  if (updateAnchorTs) {{
    replayTs = c.ts;
    writeGlobalState({{ ts: replayTs, playing, speedMs: speedSel.value }});
  }}
  counterEl.textContent = "Bar " + cursor + " / " + N;
  timeEl.textContent = c.t + " UTC" + (c.sess ? " (" + c.sess + ")" : "") + " · Anchor: " + formatUtcTs(replayTs) + " UTC";
  if (autoPan) {{
    const rect = wrap.getBoundingClientRect();
    const plotW = Math.max(200, rect.width - 78);
    const maxVisible = plotW / barWidth;
    if (cursor > viewRight - 3) {{
      viewRight = cursor + 6;
    }} else if (cursor < viewRight - maxVisible + 3) {{
      viewRight = cursor + maxVisible * 0.6;
    }}
  }}
  updateTradeHud();
  draw();
}}

function updateTradeHud() {{
  if (!TRADE) {{
    tradeHud.style.display = "none";
    return;
  }}
  tradeHud.style.display = "block";
  const curIdx = cursor - 1;
  const bar = CANDLES[curIdx];
  const isLong = TRADE.direction === "long";
  if (curIdx < TRADE.entry_idx) {{
    tradeHud.innerHTML = `<span style="color:#B8BAC6;">Setup forming — Entry in ${{TRADE.entry_idx - curIdx}} bar(s)</span>`;
  }} else if (curIdx < TRADE.exit_idx) {{
    const diff = isLong ? (bar.c - TRADE.entry_price) : (TRADE.entry_price - bar.c);
    const risk = TRADE.stop_loss ? Math.abs(TRADE.entry_price - TRADE.stop_loss) : 0;
    const liveR = risk > 0 ? (diff / risk) : 0;
    const clr = liveR >= 0 ? "#16A34A" : "#EF4444";
    tradeHud.innerHTML = `<span style="color:#FFFFFF;">OPEN ${{TRADE.direction.toUpperCase()}} (${{TRADE.lots.toFixed(2)}} lots)</span> · <span style="color:${{clr}}; font-weight:700;">Live ${{liveR >= 0 ? "+" : ""}}${{liveR.toFixed(2)}}R</span>`;
  }} else {{
    const win = TRADE.net_pnl_usd >= 0;
    const clr = win ? "#16A34A" : "#EF4444";
    const rTxt = TRADE.r_multiple !== null ? ` (${{TRADE.r_multiple >= 0 ? "+" : ""}}${{TRADE.r_multiple.toFixed(2)}}R)` : "";
    tradeHud.innerHTML = `<span style="color:#FFFFFF;">CLOSED ${{TRADE.direction.toUpperCase()}}</span> · <span style="color:${{clr}}; font-weight:700;">${{win ? "+" : ""}}$${{TRADE.net_pnl_usd.toFixed(2)}}${{rTxt}}</span>`;
  }}
}}

function stopPlay() {{
  playing = false;
  if (playTimer) clearInterval(playTimer);
  playTimer = null;
  btnPlay.textContent = "▶ Play";
  writeGlobalState({{ ts: replayTs, playing: false, speedMs: speedSel.value }});
}}

function startPlay() {{
  if (cursor >= N) setCursor(defaultPreEntryCursor() < N ? defaultPreEntryCursor() : 1, true, true);
  playing = true;
  btnPlay.textContent = "⏸ Pause";
  writeGlobalState({{ ts: replayTs, playing: true, speedMs: speedSel.value }});
  if (playTimer) clearInterval(playTimer);
  const ms = parseInt(speedSel.value, 10) || 750;
  playTimer = setInterval(() => {{
    if (cursor >= N) {{
      stopPlay();
      return;
    }}
    setCursor(cursor + 1, true, true);
  }}, ms);
}}

btnPlay.onclick = () => (playing ? stopPlay() : startPlay());
speedSel.onchange = () => {{
  writeGlobalState({{ ts: replayTs, playing, speedMs: speedSel.value }});
  if (playing) startPlay();
}};
document.getElementById("btnPrev").onclick = () => {{ stopPlay(); setCursor(cursor - 1); }};
document.getElementById("btnNext").onclick = () => {{ stopPlay(); setCursor(cursor + 1); }};
document.getElementById("btnEnd").onclick = () => {{ stopPlay(); setCursor(N); }};
document.getElementById("btnStart").onclick = () => {{
  stopPlay();
  setCursor(TRADE ? Math.max(5, TRADE.entry_idx - 5) : 10, true);
  fitView();
}};
document.getElementById("btnFit").onclick = () => fitView();
btnCut.onclick = () => {{
  cutMode = !cutMode;
  btnCut.classList.toggle("active", cutMode);
  canvas.classList.toggle("cut-mode", cutMode);
  cutHint.textContent = cutMode ? "CUT MODE ACTIVE: Click any candle to rewind/jump replay there" : "";
}};
rangeEl.oninput = () => {{ stopPlay(); setCursor(parseInt(rangeEl.value, 10), true); }};

shell.addEventListener("keydown", (e) => {{
  if (e.code === "Space") {{ e.preventDefault(); playing ? stopPlay() : startPlay(); }}
  else if (e.code === "ArrowRight") {{ e.preventDefault(); stopPlay(); setCursor(cursor + 1); }}
  else if (e.code === "ArrowLeft") {{ e.preventDefault(); stopPlay(); setCursor(cursor - 1); }}
}});

canvas.addEventListener("wheel", (e) => {{
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const plotW = rect.width - 78;
  const mouseX = Math.min(plotW, Math.max(0, e.clientX - rect.left));
  const distFromRight = (plotW - mouseX) / barWidth;
  const anchorIdx = viewRight - distFromRight;
  const factor = e.deltaY < 0 ? 1.15 : 0.87;
  barWidth = Math.max(3, Math.min(40, barWidth * factor));
  viewRight = anchorIdx + (plotW - mouseX) / barWidth;
  draw();
}}, {{ passive: false }});

canvas.addEventListener("mousedown", (e) => {{
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const plotW = rect.width - 78;
  if (cutMode && x <= plotW) {{
    const idx = Math.floor(viewRight - (plotW - x) / barWidth);
    const clamped = Math.max(1, Math.min(N, idx + 1));
    stopPlay();
    setCursor(clamped, false);
    cutMode = false;
    btnCut.classList.remove("active");
    canvas.classList.remove("cut-mode");
    cutHint.textContent = "";
    return;
  }}
  dragging = true;
  dragStartX = e.clientX;
  dragStartRight = viewRight;
}});

window.addEventListener("mouseup", () => {{ dragging = false; }});
window.addEventListener("mousemove", (e) => {{
  const rect = canvas.getBoundingClientRect();
  if (dragging) {{
    const dx = e.clientX - dragStartX;
    viewRight = dragStartRight - dx / barWidth;
    draw();
    return;
  }}
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  if (x >= 0 && x <= rect.width && y >= 0 && y <= rect.height) {{
    hoverX = x; hoverY = y;
    draw();
  }} else if (hoverX !== null) {{
    hoverX = null; hoverY = null;
    draw();
  }}
}});

function draw() {{
  const rect = wrap.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(rect.width * dpr);
  canvas.height = Math.floor(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const W = rect.width;
  const H = rect.height;
  const rightAxisW = 78;
  const bottomAxisH = 26;
  const plotW = W - rightAxisW;
  const plotH = H - bottomAxisH;

  ctx.fillStyle = "#1E2028";
  ctx.fillRect(0, 0, W, H);

  const visibleCount = plotW / barWidth;
  const leftFloat = viewRight - visibleCount;
  const startIdx = Math.max(0, Math.floor(leftFloat));
  const endIdx = Math.min(cursor - 1, Math.ceil(viewRight));

  const idxToX = (i) => plotW - (viewRight - i) * barWidth + barWidth * 0.5;

  // Determine Y price scale from visible revealed candles + active SL/TP if in view
  let minP = Infinity, maxP = -Infinity, maxV = 0;
  for (let i = startIdx; i <= endIdx; i++) {{
    const c = CANDLES[i];
    if (c.l < minP) minP = c.l;
    if (c.h > maxP) maxP = c.h;
    if (c.v > maxV) maxV = c.v;
  }}
  if (TRADE && (cursor - 1) >= TRADE.entry_idx && TRADE.entry_idx <= endIdx && TRADE.exit_idx >= startIdx) {{
    if (TRADE.stop_loss !== null) {{ minP = Math.min(minP, TRADE.stop_loss); maxP = Math.max(maxP, TRADE.stop_loss); }}
    if (TRADE.take_profit !== null) {{ minP = Math.min(minP, TRADE.take_profit); maxP = Math.max(maxP, TRADE.take_profit); }}
  }}
  if (!isFinite(minP) || !isFinite(maxP)) {{ minP = 0; maxP = 1; }}
  const pad = Math.max((maxP - minP) * 0.12, 1e-5);
  minP -= pad; maxP += pad;
  const priceToY = (p) => plotH * (1 - (p - minP) / (maxP - minP));
  const yToPrice = (y) => minP + (1 - y / plotH) * (maxP - minP);

  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, plotW, plotH);
  ctx.clip();

  // Horizontal grid lines
  ctx.strokeStyle = "#2A2C37";
  ctx.lineWidth = 1;
  for (let g = 1; g <= 5; g++) {{
    const gy = (plotH / 6) * g;
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(plotW, gy); ctx.stroke();
  }}

  // Session backgrounds
  if (OPTS.sessions) {{
    for (let i = startIdx; i <= endIdx; i++) {{
      const s = CANDLES[i].sess;
      let fill = null;
      if (s === "London") fill = "rgba(216,18,91,0.06)";
      else if (s === "New York") fill = "rgba(22,163,74,0.06)";
      else if (s === "London-NY Overlap") fill = "rgba(255,255,255,0.05)";
      if (fill) {{
        ctx.fillStyle = fill;
        ctx.fillRect(idxToX(i) - barWidth * 0.5, 0, barWidth + 0.5, plotH);
      }}
    }}
  }}

  // PDH / PDL, S/R, and SMA 20 / SMA 80 lines (strictly revealed up to replay cursor)
  function drawLineSeries(field, color, dash, width = 1) {{
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    let started = false;
    for (let i = startIdx; i <= endIdx; i++) {{
      const val = CANDLES[i][field];
      if (val === null) {{ started = false; continue; }}
      const x = idxToX(i);
      const y = priceToY(val);
      if (!started) {{ ctx.moveTo(x, y); started = true; }} else ctx.lineTo(x, y);
    }}
    ctx.stroke();
    ctx.setLineDash([]);
  }}
  if (OPTS.pdh_pdl) {{
    drawLineSeries("pdh", "rgba(184,186,198,0.55)", [3, 3]);
    drawLineSeries("pdl", "rgba(184,186,198,0.55)", [3, 3]);
  }}
  if (OPTS.sma) {{
    drawLineSeries("sma20", "#38BDF8", [], 1.7);
    drawLineSeries("sma80", "#F59E0B", [], 1.9);
  }}
  if (OPTS.smc) {{
    drawLineSeries("sup", "rgba(22,163,74,0.55)", [5, 4]);
    drawLineSeries("res", "rgba(239,68,68,0.55)", [5, 4]);
    const lastC = CANDLES[cursor - 1];
    if (lastC.bob_l !== null && lastC.bob_h !== null) {{
      ctx.fillStyle = "rgba(22,163,74,0.14)";
      ctx.fillRect(0, priceToY(lastC.bob_h), plotW, priceToY(lastC.bob_l) - priceToY(lastC.bob_h));
    }}
    if (lastC.sob_l !== null && lastC.sob_h !== null) {{
      ctx.fillStyle = "rgba(239,68,68,0.14)";
      ctx.fillRect(0, priceToY(lastC.sob_h), plotW, priceToY(lastC.sob_l) - priceToY(lastC.sob_h));
    }}
    if (lastC.bfvg_l !== null && lastC.bfvg_h !== null) {{
      ctx.fillStyle = "rgba(216,18,91,0.12)";
      ctx.fillRect(0, priceToY(lastC.bfvg_h), plotW, priceToY(lastC.bfvg_l) - priceToY(lastC.bfvg_h));
    }}
  }}

  // TradingView Long/Short Position Tool shaded box (drawn only once Entry is reached)
  if (TRADE && (cursor - 1) >= TRADE.entry_idx) {{
    const x0 = idxToX(TRADE.entry_idx);
    const endBoxIdx = Math.min(cursor - 1, TRADE.exit_idx);
    const x1 = Math.max(x0 + barWidth, idxToX(endBoxIdx) + barWidth * 0.5);
    const yEnt = priceToY(TRADE.entry_price);
    if (TRADE.take_profit !== null) {{
      const yTp = priceToY(TRADE.take_profit);
      ctx.fillStyle = "rgba(22, 163, 74, 0.14)";
      ctx.fillRect(x0, Math.min(yEnt, yTp), x1 - x0, Math.abs(yTp - yEnt));
      ctx.strokeStyle = "#16A34A"; ctx.lineWidth = 1.5; ctx.setLineDash([5, 3]);
      ctx.beginPath(); ctx.moveTo(x0, yTp); ctx.lineTo(x1, yTp); ctx.stroke();
    }}
    if (TRADE.stop_loss !== null) {{
      const ySl = priceToY(TRADE.stop_loss);
      ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
      ctx.fillRect(x0, Math.min(yEnt, ySl), x1 - x0, Math.abs(ySl - yEnt));
      ctx.strokeStyle = "#EF4444"; ctx.lineWidth = 1.5; ctx.setLineDash([5, 3]);
      ctx.beginPath(); ctx.moveTo(x0, ySl); ctx.lineTo(x1, ySl); ctx.stroke();
    }}
    ctx.setLineDash([]);
    ctx.strokeStyle = "#D8125B"; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x0, yEnt); ctx.lineTo(x1, yEnt); ctx.stroke();
  }}

  // Volume bars (bottom 14%)
  if (maxV > 0) {{
    const volH = plotH * 0.14;
    for (let i = startIdx; i <= endIdx; i++) {{
      const c = CANDLES[i];
      const vh = (c.v / maxV) * volH;
      const x = idxToX(i);
      ctx.fillStyle = c.c >= c.o ? "rgba(22,163,74,0.28)" : "rgba(239,68,68,0.28)";
      ctx.fillRect(x - barWidth * 0.35, plotH - vh, Math.max(1, barWidth * 0.7), vh);
    }}
  }}

  // Candlesticks
  const bodyW = Math.max(1.5, barWidth * 0.66);
  for (let i = startIdx; i <= endIdx; i++) {{
    const c = CANDLES[i];
    const x = idxToX(i);
    const up = c.c >= c.o;
    const clr = up ? "#16A34A" : "#EF4444";
    const yH = priceToY(c.h);
    const yL = priceToY(c.l);
    const yO = priceToY(c.o);
    const yC = priceToY(c.c);

    ctx.strokeStyle = clr;
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x, yH); ctx.lineTo(x, yL); ctx.stroke();

    ctx.fillStyle = clr;
    const top = Math.min(yO, yC);
    const bh = Math.max(1.5, Math.abs(yC - yO));
    ctx.fillRect(x - bodyW * 0.5, top, bodyW, bh);

    // SMC Marker tags
    if (OPTS.smc) {{
      ctx.font = "bold 10px sans-serif";
      ctx.textAlign = "center";
      if (c.bos_b) {{ ctx.fillStyle = "#16A34A"; ctx.fillText("BOS", x, yH - 6); }}
      if (c.choch_b) {{ ctx.fillStyle = "#16A34A"; ctx.fillText("CHoCH", x, yH - 16); }}
      if (c.bos_s) {{ ctx.fillStyle = "#EF4444"; ctx.fillText("BOS", x, yL + 13); }}
      if (c.choch_s) {{ ctx.fillStyle = "#EF4444"; ctx.fillText("CHoCH", x, yL + 23); }}
      if (c.sw_b || c.sw_s) {{ ctx.fillStyle = "#D8125B"; ctx.fillText("◆", x, c.sw_b ? yL + 12 : yH - 5); }}
    }}
  }}

  // Entry & Exit markers
  if (TRADE && (cursor - 1) >= TRADE.entry_idx) {{
    const xe = idxToX(TRADE.entry_idx);
    const ye = priceToY(TRADE.entry_price);
    ctx.fillStyle = "#D8125B";
    ctx.beginPath(); ctx.arc(xe, ye, 5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = "#FFFFFF"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "left";
    ctx.fillText("ENTRY", xe + 7, ye + 4);
  }}
  if (TRADE && (cursor - 1) >= TRADE.exit_idx) {{
    const xx = idxToX(TRADE.exit_idx);
    const yx = priceToY(TRADE.exit_price);
    const win = TRADE.net_pnl_usd >= 0;
    ctx.fillStyle = win ? "#16A34A" : "#EF4444";
    ctx.beginPath(); ctx.arc(xx, yx, 5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = "#FFFFFF"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "left";
    ctx.fillText("EXIT", xx + 7, yx + 4);
  }}

  // Blue vertical replay marker & horizontal dotted instantaneous price line
  if (cursor <= N) {{
    const xf = idxToX(cursor - 1) + barWidth * 0.5;
    ctx.strokeStyle = "#38BDF8";
    ctx.lineWidth = 1.75;
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(xf, 0); ctx.lineTo(xf, plotH); ctx.stroke();

    const yLive = priceToY(CANDLES[cursor - 1].c);
    ctx.strokeStyle = "#D8125B";
    ctx.lineWidth = 1.25;
    ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.moveTo(0, yLive); ctx.lineTo(plotW, yLive); ctx.stroke();
    ctx.setLineDash([]);
  }}

  // SMA 20 & SMA 80 top-right canvas legend
  if (OPTS.sma) {{
    const curBar = CANDLES[cursor - 1];
    const s20 = curBar.sma20 !== null ? curBar.sma20.toFixed(DEC) : "--";
    const s80 = curBar.sma80 !== null ? curBar.sma80.toFixed(DEC) : "--";
    const legendTxt20 = "SMA20: " + s20;
    const legendTxt80 = "SMA80: " + s80;
    ctx.font = "600 11px ui-monospace, monospace";
    const boxW = 248;
    const boxX = Math.max(12, plotW - boxW - 10);
    ctx.fillStyle = "rgba(44, 46, 57, 0.85)";
    ctx.fillRect(boxX, 10, boxW, 22);
    ctx.strokeStyle = "#454753";
    ctx.lineWidth = 1;
    ctx.strokeRect(boxX, 10, boxW, 22);
    ctx.textAlign = "left";
    ctx.fillStyle = "#38BDF8";
    ctx.fillText(legendTxt20, boxX + 8, 25);
    ctx.fillStyle = "#F59E0B";
    ctx.fillText(legendTxt80, boxX + 128, 25);
  }}

  ctx.restore();

  // Right price axis
  ctx.fillStyle = "#23252E";
  ctx.fillRect(plotW, 0, rightAxisW, plotH);
  ctx.strokeStyle = "#454753";
  ctx.beginPath(); ctx.moveTo(plotW, 0); ctx.lineTo(plotW, plotH); ctx.stroke();
  ctx.fillStyle = "#B8BAC6";
  ctx.font = "11px monospace";
  ctx.textAlign = "left";
  for (let g = 1; g <= 5; g++) {{
    const gy = (plotH / 6) * g;
    ctx.fillText(yToPrice(gy).toFixed(DEC), plotW + 6, gy + 4);
  }}

  // Current live price tag on right axis
  const lastClose = CANDLES[cursor - 1].c;
  const yLast = priceToY(lastClose);
  ctx.fillStyle = "#D8125B";
  ctx.fillRect(plotW + 1, yLast - 9, rightAxisW - 3, 18);
  ctx.fillStyle = "#FFFFFF";
  ctx.font = "bold 11px monospace";
  ctx.fillText(lastClose.toFixed(DEC), plotW + 6, yLast + 4);

  // Bottom time axis
  ctx.fillStyle = "#23252E";
  ctx.fillRect(0, plotH, W, bottomAxisH);
  ctx.strokeStyle = "#454753";
  ctx.beginPath(); ctx.moveTo(0, plotH); ctx.lineTo(W, plotH); ctx.stroke();
  ctx.fillStyle = "#B8BAC6";
  ctx.font = "11px monospace";
  ctx.textAlign = "center";
  const labelStep = Math.max(1, Math.ceil(115 / barWidth));
  for (let i = startIdx; i <= endIdx; i += labelStep) {{
    const x = idxToX(i);
    if (x > 35 && x < plotW - 35) {{
      ctx.fillText(CANDLES[i].t.slice(5), x, plotH + 17);
    }}
  }}

  // Crosshair & OHLCV HUD
  if (hoverX !== null && hoverY !== null && hoverX <= plotW && hoverY <= plotH) {{
    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(hoverX, 0); ctx.lineTo(hoverX, plotH); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, hoverY); ctx.lineTo(plotW, hoverY); ctx.stroke();
    ctx.setLineDash([]);

    const hp = yToPrice(hoverY);
    ctx.fillStyle = "#454753";
    ctx.fillRect(plotW + 1, hoverY - 9, rightAxisW - 3, 18);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(hp.toFixed(DEC), plotW + 6, hoverY + 4);

    const hIdx = Math.floor(viewRight - (plotW - hoverX) / barWidth);
    if (hIdx >= 0 && hIdx < cursor) {{
      const hc = CANDLES[hIdx];
      const clr = hc.c >= hc.o ? "#16A34A" : "#EF4444";
      let smaTxt = "";
      if (OPTS.sma) {{
        const s20 = hc.sma20 !== null ? hc.sma20.toFixed(DEC) : "--";
        const s80 = hc.sma80 !== null ? hc.sma80.toFixed(DEC) : "--";
        smaTxt = ` · <span style="color:#38BDF8;">SMA20:${{s20}}</span> <span style="color:#F59E0B;">SMA80:${{s80}}</span>`;
      }}
      ohlcHud.innerHTML = `${{hc.t}} · O:${{hc.o.toFixed(DEC)}} H:${{hc.h.toFixed(DEC)}} L:${{hc.l.toFixed(DEC)}} <span style="color:${{clr}};font-weight:700;">C:${{hc.c.toFixed(DEC)}}</span>${{smaTxt}}`;
    }}
  }}
}}

window.addEventListener("resize", draw);
setCursor(cursor, false, false);
fitView();
if (shouldResumePlay && cursor < N) {{
  startPlay();
}}
</script>
</body>
</html>
"""
    st.iframe(html, width="stretch", height=height)
    return enriched
