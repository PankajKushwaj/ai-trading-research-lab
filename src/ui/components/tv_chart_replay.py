from __future__ import annotations

from bisect import bisect_right
from datetime import datetime, timedelta, timezone
import json
import math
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


def compute_nice_price_step(price_range: float, target_ticks: int = 6) -> float:
    """Compute a TradingView-style 1-2-2.5-5*10^n price interval for any instrument."""
    if price_range <= 0 or target_ticks <= 0:
        return 1.0
    rough = price_range / target_ticks
    exp = math.floor(math.log10(rough))
    mag = 10.0 ** exp
    frac = rough / mag
    if frac <= 1.0:
        nice = 1.0
    elif frac <= 2.0:
        nice = 2.0
    elif frac <= 2.5:
        nice = 2.5
    elif frac <= 5.0:
        nice = 5.0
    else:
        nice = 10.0
    return nice * mag


def format_axis_timestamp(
    ts_unix: int,
    timeframe: str,
    tz_name: str = "UTC",
    is_day_boundary: bool = False,
) -> str:
    """Format a candle timestamp for M1..MN1 in UTC or Asia/Kolkata (IST)."""
    offset = timedelta(hours=5, minutes=30) if tz_name in ("Asia/Kolkata", "IST") else timedelta(0)
    dt = datetime.fromtimestamp(int(ts_unix), tz=timezone.utc) + offset
    tf = timeframe.upper()
    if tf == "MN1":
        return dt.strftime("%b %Y")
    if tf == "W1":
        return dt.strftime("%d %b %Y")
    if tf == "D1":
        return dt.strftime("%d %b")
    if is_day_boundary:
        return dt.strftime("%d %b")
    return dt.strftime("%H:%M")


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
    drawings: list[dict[str, Any]] | None = None,
    instrument_spec: dict[str, Any] | None = None,
    height: int = 630,
) -> pd.DataFrame:
    """Render an interactive TradingView-style Chart Replay widget inside Streamlit."""
    enriched, payload = _prepare_enriched_and_payload(
        df_candles,
        trade=trade,
        price_decimals=price_decimals,
        warmup_bars=warmup_bars,
    )
    if instrument_spec is None:
        try:
            from src.core.instrument_specs import InstrumentRegistry

            instrument_spec = InstrumentRegistry().get(symbol).to_dict()
        except Exception:
            instrument_spec = {
                "symbol": symbol.upper(),
                "contract_size": 100.0,
                "point_size": 10 ** (-price_decimals),
                "pip_size": 10 ** (-max(1, price_decimals - 1)),
                "price_decimals": int(price_decimals),
                "min_lot": 0.01,
                "max_lot": 100.0,
                "lot_step": 0.01,
            }

    payload["symbol"] = symbol.upper()
    payload["timeframe"] = timeframe.upper()
    payload["context_key"] = replay_context_key or f"{symbol.upper()}_{'trade' if trade else 'free'}"
    payload["drawings"] = list(drawings or [])
    payload["spec"] = instrument_spec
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
  .tv-main-row {{
    display: flex; flex: 1; min-height: 0; width: 100%; position: relative;
  }}
  .tv-left-bar {{
    width: 44px; background: #23252E; border-right: 1px solid #454753;
    display: flex; flex-direction: column; align-items: center;
    padding: 6px 4px; gap: 5px; position: relative; z-index: 20;
  }}
  .tv-tool-btn {{
    width: 34px; height: 30px; border-radius: 5px; border: 1px solid #454753;
    background: #2C2E39; color: #FFFFFF; font-size: 14px; font-weight: 600;
    cursor: pointer; display: flex; align-items: center; justify-content: center;
  }}
  .tv-tool-btn:hover {{ background: #454753; }}
  .tv-tool-btn.active {{ background: #D8125B; border-color: #FFFFFF; }}
  .tv-flyout {{
    position: absolute; left: 46px; top: 36px; z-index: 30;
    background: #2C2E39; border: 1px solid #565866; border-radius: 7px;
    padding: 6px; display: none; flex-direction: column; gap: 4px;
    min-width: 175px; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }}
  .tv-flyout.open {{ display: flex; }}
  .tv-flyout-title {{
    font-size: 10px; font-weight: 700; text-transform: uppercase; color: #B8BAC6;
    padding: 2px 6px; border-bottom: 1px solid #454753; margin-bottom: 2px;
  }}
  .tv-flyout-item {{
    display: flex; align-items: center; gap: 8px; padding: 5px 8px;
    border-radius: 5px; border: 1px solid transparent; background: transparent;
    color: #FFFFFF; font-size: 12px; cursor: pointer; text-align: left;
  }}
  .tv-flyout-item:hover {{ background: #454753; }}
  .tv-flyout-item.active {{ background: #D8125B; border-color: #FFFFFF; }}
  .tv-canvas-wrap {{
    position: relative; flex: 1; min-width: 0; overflow: hidden;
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
      <button class="tv-btn" id="btnLongTool" title="Place Long Position on chart">📈 Long</button>
      <button class="tv-btn" id="btnShortTool" title="Place Short Position on chart">📉 Short</button>
      <button class="tv-btn" id="btnLockPos" title="Lock / Unlock selected position">🔓 Lock</button>
      <button class="tv-btn" id="btnDupPos" title="Duplicate selected position">⧉ Dup</button>
      <button class="tv-btn" id="btnResetPos" title="Reset selected position SL/TP">↺ Reset</button>
      <button class="tv-btn" id="btnDelPos" title="Delete selected position">🗑 Del</button>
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
  <div class="tv-scrubber" style="background:#20222B; gap:6px; flex-wrap:wrap;">
    <select class="tv-select" id="tzSel" title="Display Timezone">
      <option value="UTC" selected>UTC</option>
      <option value="Asia/Kolkata">IST (UTC+5:30)</option>
    </select>
    <button class="tv-btn active" id="btnXAuto" title="Toggle X-Axis Auto Scale">X Auto: ON</button>
    <button class="tv-btn" id="btnResetX" title="Reset X-Axis">↺ X</button>
    <button class="tv-btn active" id="btnYAuto" title="Toggle Y-Axis Auto Scale">Y Auto: ON</button>
    <button class="tv-btn" id="btnResetY" title="Reset Y-Axis">↺ Y</button>
    <button class="tv-btn" id="btnYZoomIn" title="Increase Vertical Zoom">Y+</button>
    <button class="tv-btn" id="btnYZoomOut" title="Decrease Vertical Zoom">Y-</button>
    <button class="tv-btn" id="btnLockY" title="Lock / Unlock Price Scale">🔓 Y</button>
    <button class="tv-btn" id="btnFlipY" title="Switch Price Scale Left / Right">⇄ R/L</button>
    <button class="tv-btn" id="btnResetBoth" title="Reset Both Axes">Reset Both</button>
    <button class="tv-btn" id="btnFitAll" title="Fit All Revealed Candles">Fit All</button>
    <input id="yMinInput" type="number" step="any" placeholder="Y Min" style="width:74px;background:#1E2028;color:#fff;border:1px solid #454753;border-radius:4px;padding:2px 5px;font-size:11px;" />
    <input id="yMaxInput" type="number" step="any" placeholder="Y Max" style="width:74px;background:#1E2028;color:#fff;border:1px solid #454753;border-radius:4px;padding:2px 5px;font-size:11px;" />
    <button class="tv-btn" id="btnApplyYRange" title="Apply Manual Price Range">Set Y</button>
  </div>
  <div class="tv-main-row">
    <div class="tv-left-bar" id="leftDrawBar">
      <button class="tv-tool-btn active" id="btnCursorTool" title="Cursor / Select Mode (Exit Drawing)">⌖</button>
      <button class="tv-tool-btn" id="grpTrendBtn" title="Trend Line Tools">╱</button>
      <button class="tv-tool-btn" id="grpShapeBtn" title="Shape Tools">▭</button>
      <div style="width:26px;height:1px;background:#454753;margin:2px 0;"></div>
      <input type="color" id="drawColorInput" value="#38BDF8" title="Drawing Color" style="width:28px;height:24px;border:1px solid #454753;border-radius:4px;background:#1E2028;cursor:pointer;padding:0;" />
      <select id="drawWidthSel" title="Line Thickness" style="width:36px;background:#2C2E39;color:#fff;border:1px solid #454753;border-radius:4px;font-size:10px;padding:2px 0;">
        <option value="1">1px</option>
        <option value="2" selected>2px</option>
        <option value="3">3px</option>
        <option value="4">4px</option>
      </select>
      <select id="drawStyleSel" title="Line Style" style="width:36px;background:#2C2E39;color:#fff;border:1px solid #454753;border-radius:4px;font-size:10px;padding:2px 0;">
        <option value="solid" selected>—</option>
        <option value="dashed">- -</option>
        <option value="dotted">···</option>
      </select>
      <div style="width:26px;height:1px;background:#454753;margin:2px 0;"></div>
      <button class="tv-tool-btn" id="btnDrawUndo" title="Undo Drawing Action">↶</button>
      <button class="tv-tool-btn" id="btnDrawRedo" title="Redo Drawing Action">↷</button>
      <button class="tv-tool-btn" id="btnDrawDup" title="Duplicate Selected Drawing">⧉</button>
      <button class="tv-tool-btn" id="btnDrawDel" title="Delete Selected Drawing">🗑</button>

      <div class="tv-flyout" id="flyTrend">
        <div class="tv-flyout-title">Trend Line Tools</div>
        <button class="tv-flyout-item" data-tool="trend_line" title="Trend Line"><span>╱</span><span>Trend Line</span></button>
        <button class="tv-flyout-item" data-tool="horizontal_line" title="Horizontal Line"><span>―</span><span>Horizontal Line</span></button>
        <button class="tv-flyout-item" data-tool="vertical_line" title="Vertical Line"><span>│</span><span>Vertical Line</span></button>
        <button class="tv-flyout-item" data-tool="ray" title="Ray"><span>↗</span><span>Ray</span></button>
        <button class="tv-flyout-item" data-tool="extended_line" title="Extended Line"><span>⟷</span><span>Extended Line</span></button>
        <button class="tv-flyout-item" data-tool="horizontal_ray" title="Horizontal Ray"><span>↦</span><span>Horizontal Ray</span></button>
      </div>

      <div class="tv-flyout" id="flyShape" style="top:72px;">
        <div class="tv-flyout-title">Shape Tools</div>
        <button class="tv-flyout-item" data-tool="rectangle" title="Rectangle"><span>▭</span><span>Rectangle</span></button>
        <button class="tv-flyout-item" data-tool="ellipse" title="Ellipse / Circle"><span>◯</span><span>Ellipse / Circle</span></button>
        <button class="tv-flyout-item" data-tool="triangle" title="Triangle"><span>△</span><span>Triangle</span></button>
        <button class="tv-flyout-item" data-tool="polyline" title="Polyline (Click points, Double-click to finish)"><span>⟋</span><span>Polyline</span></button>
        <button class="tv-flyout-item" data-tool="brush" title="Brush / Freehand Drawing"><span>✎</span><span>Brush / Freehand</span></button>
      </div>
    </div>
    <div class="tv-canvas-wrap" id="wrap">
      <canvas id="tvCanvas"></canvas>
      <div class="tv-status-pill" id="tradeHud" style="display:none;"></div>
    </div>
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
const SPEC = PAYLOAD.spec || {{ contract_size: 100, point_size: 0.01, pip_size: 0.1, min_lot: 0.01, max_lot: 100, lot_step: 0.01 }};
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

function formatUtcTs(ts, tz = "UTC") {{
  const shift = tz === "Asia/Kolkata" ? 19800 : 0;
  const d = new Date((ts + shift) * 1000);
  return d.toISOString().slice(0, 16).replace("T", " ");
}}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function formatAxisTs(ts, tf, tz, isDayBoundary) {{
  const shift = tz === "Asia/Kolkata" ? 19800 : 0;
  const d = new Date((ts + shift) * 1000);
  const dd = String(d.getUTCDate()).padStart(2, "0");
  const mmm = MONTHS[d.getUTCMonth()];
  const yyyy = d.getUTCFullYear();
  const hhmm = String(d.getUTCHours()).padStart(2, "0") + ":" + String(d.getUTCMinutes()).padStart(2, "0");
  if (tf === "MN1") return `${{mmm}} ${{yyyy}}`;
  if (tf === "W1") return `${{dd}} ${{mmm}} ${{yyyy}}`;
  if (tf === "D1") return `${{dd}} ${{mmm}}`;
  if (isDayBoundary) return `${{dd}} ${{mmm}}`;
  return hhmm;
}}

function dayKey(ts, tz) {{
  const shift = tz === "Asia/Kolkata" ? 19800 : 0;
  return new Date((ts + shift) * 1000).toISOString().slice(0, 10);
}}

function nicePriceStep(range, targetTicks = 6) {{
  if (!(range > 0) || targetTicks <= 0) return 1;
  const rough = range / targetTicks;
  const exp = Math.floor(Math.log10(rough));
  const mag = Math.pow(10, exp);
  const frac = rough / mag;
  let nice = 10;
  if (frac <= 1) nice = 1;
  else if (frac <= 2) nice = 2;
  else if (frac <= 2.5) nice = 2.5;
  else if (frac <= 5) nice = 5;
  return nice * mag;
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

// Dual-Axis Smart Auto Scale state (independent X & Y)
let tzName = "UTC";
let xAutoScale = true;
let yAutoScale = true;
let yLocked = false;
let ySide = "right"; // "right" | "left"
let manualMinP = null;
let manualMaxP = null;

let barWidth = 10;
let viewRight = Math.max(cursor + 8, 30);
let hoverX = null;
let hoverY = null;
let dragging = false;
let yAxisDrag = false;
let dragStartX = 0;
let dragStartY = 0;
let dragStartRight = 0;
let dragStartMinP = 0;
let dragStartMaxP = 1;

const tzSel = document.getElementById("tzSel");
const btnXAuto = document.getElementById("btnXAuto");
const btnResetX = document.getElementById("btnResetX");
const btnYAuto = document.getElementById("btnYAuto");
const btnResetY = document.getElementById("btnResetY");
const btnYZoomIn = document.getElementById("btnYZoomIn");
const btnYZoomOut = document.getElementById("btnYZoomOut");
const btnLockY = document.getElementById("btnLockY");
const btnFlipY = document.getElementById("btnFlipY");
const btnResetBoth = document.getElementById("btnResetBoth");
const btnFitAll = document.getElementById("btnFitAll");
const yMinInput = document.getElementById("yMinInput");
const yMaxInput = document.getElementById("yMaxInput");
const btnApplyYRange = document.getElementById("btnApplyYRange");

function syncAxisButtons() {{
  btnXAuto.textContent = xAutoScale ? "X Auto: ON" : "X Auto: OFF";
  btnXAuto.classList.toggle("active", xAutoScale);
  btnYAuto.textContent = yAutoScale ? "Y Auto: ON" : "Y Auto: OFF";
  btnYAuto.classList.toggle("active", yAutoScale);
  btnLockY.textContent = yLocked ? "🔒 Y" : "🔓 Y";
  btnLockY.classList.toggle("active", yLocked);
  btnFlipY.textContent = ySide === "right" ? "⇄ Right" : "⇄ Left";
}}

function fitView() {{
  const rect = wrap.getBoundingClientRect();
  const plotW = Math.max(200, rect.width - 78);
  const visibleBars = Math.min(Math.max(cursor + 10, 28), 110);
  barWidth = Math.max(4, Math.min(28, plotW / visibleBars));
  viewRight = cursor + 6;
  draw();
}}

function fitAllData() {{
  const rect = wrap.getBoundingClientRect();
  const plotW = Math.max(200, rect.width - 78);
  const count = Math.max(10, cursor);
  barWidth = Math.max(2, Math.min(28, plotW / (count + 4)));
  viewRight = cursor + 2;
  xAutoScale = false;
  yAutoScale = true;
  manualMinP = null;
  manualMaxP = null;
  syncAxisButtons();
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
  const tzTag = tzName === "Asia/Kolkata" ? "IST" : "UTC";
  timeEl.textContent = formatUtcTs(c.ts, tzName) + " " + tzTag + (c.sess ? " (" + c.sess + ")" : "") + " · Anchor: " + formatUtcTs(replayTs, tzName) + " " + tzTag;
  if (autoPan && xAutoScale) {{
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

tzSel.onchange = () => {{
  tzName = tzSel.value;
  setCursor(cursor, false, false);
}};
btnXAuto.onclick = () => {{
  xAutoScale = !xAutoScale;
  if (xAutoScale) fitView();
  syncAxisButtons();
}};
btnResetX.onclick = () => {{
  xAutoScale = true;
  fitView();
  syncAxisButtons();
}};
btnYAuto.onclick = () => {{
  yAutoScale = !yAutoScale;
  if (!yAutoScale && (manualMinP === null || manualMaxP === null)) {{
    manualMinP = lastScale.minP;
    manualMaxP = lastScale.maxP;
  }}
  syncAxisButtons();
  draw();
}};
btnResetY.onclick = () => {{
  yAutoScale = true;
  manualMinP = null;
  manualMaxP = null;
  syncAxisButtons();
  draw();
}};
btnYZoomIn.onclick = () => {{
  if (yLocked) return;
  const curMin = yAutoScale ? lastScale.minP : manualMinP;
  const curMax = yAutoScale ? lastScale.maxP : manualMaxP;
  const mid = (curMin + curMax) * 0.5;
  const half = Math.max((curMax - curMin) * 0.38, 1e-6);
  yAutoScale = false;
  manualMinP = mid - half;
  manualMaxP = mid + half;
  syncAxisButtons();
  draw();
}};
btnYZoomOut.onclick = () => {{
  if (yLocked) return;
  const curMin = yAutoScale ? lastScale.minP : manualMinP;
  const curMax = yAutoScale ? lastScale.maxP : manualMaxP;
  const mid = (curMin + curMax) * 0.5;
  const half = Math.max((curMax - curMin) * 0.65, 1e-6);
  yAutoScale = false;
  manualMinP = mid - half;
  manualMaxP = mid + half;
  syncAxisButtons();
  draw();
}};
btnLockY.onclick = () => {{
  yLocked = !yLocked;
  if (yLocked && yAutoScale) {{
    yAutoScale = false;
    manualMinP = lastScale.minP;
    manualMaxP = lastScale.maxP;
  }}
  syncAxisButtons();
}};
btnFlipY.onclick = () => {{
  ySide = ySide === "right" ? "left" : "right";
  syncAxisButtons();
  draw();
}};
btnResetBoth.onclick = () => {{
  xAutoScale = true;
  yAutoScale = true;
  yLocked = false;
  manualMinP = null;
  manualMaxP = null;
  fitView();
  syncAxisButtons();
}};
btnFitAll.onclick = () => fitAllData();
btnApplyYRange.onclick = () => {{
  const vMin = parseFloat(yMinInput.value);
  const vMax = parseFloat(yMaxInput.value);
  if (isFinite(vMin) && isFinite(vMax) && vMax > vMin) {{
    yAutoScale = false;
    manualMinP = vMin;
    manualMaxP = vMax;
    syncAxisButtons();
    draw();
  }}
}};
syncAxisButtons();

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
const POS_STORE_KEY = "trl_pos_drawings_" + PAYLOAD.symbol;
const btnLongTool = document.getElementById("btnLongTool");
const btnShortTool = document.getElementById("btnShortTool");
const btnLockPos = document.getElementById("btnLockPos");
const btnDupPos = document.getElementById("btnDupPos");
const btnResetPos = document.getElementById("btnResetPos");
const btnDelPos = document.getElementById("btnDelPos");

let placeMode = null; // "long" | "short" | null
let posDrawings = [];
let selectedPosId = null;
let posDrag = null; // {{ id, mode: "tp"|"sl"|"entry"|"right"|"move", startY, startX, orig }}
let lastScale = {{ minP: 0, maxP: 1, plotH: 400, plotW: 600 }};

function loadPosDrawings() {{
  let local = [];
  try {{
    if (window.parent && window.parent !== window && window.parent.__trlPosDrawings && window.parent.__trlPosDrawings[POS_STORE_KEY]) {{
      local = window.parent.__trlPosDrawings[POS_STORE_KEY];
    }} else {{
      const raw = window.localStorage.getItem(POS_STORE_KEY);
      if (raw) local = JSON.parse(raw);
    }}
  }} catch (e) {{}}
  const map = new Map();
  for (const d of (PAYLOAD.drawings || [])) map.set(d.drawing_id, d);
  for (const d of (Array.isArray(local) ? local : [])) {{
    if (!map.has(d.drawing_id)) map.set(d.drawing_id, d);
    else map.set(d.drawing_id, d);
  }}
  posDrawings = Array.from(map.values());
  if (posDrawings.length > 0 && !selectedPosId) selectedPosId = posDrawings[0].drawing_id;
}}

function savePosDrawings() {{
  try {{
    if (window.parent && window.parent !== window) {{
      window.parent.__trlPosDrawings = window.parent.__trlPosDrawings || {{}};
      window.parent.__trlPosDrawings[POS_STORE_KEY] = posDrawings;
    }}
  }} catch (e) {{}}
  try {{
    window.localStorage.setItem(POS_STORE_KEY, JSON.stringify(posDrawings));
  }} catch (e) {{}}
}}

function computeJsPosMetrics(d) {{
  const isLong = d.direction === "long";
  const riskPrice = isLong ? (d.entry_price - d.stop_loss) : (d.stop_loss - d.entry_price);
  const rewardPrice = isLong ? (d.take_profit - d.entry_price) : (d.entry_price - d.take_profit);
  const pt = SPEC.point_size || Math.pow(10, -DEC);
  const cs = SPEC.contract_size || 100;
  const bal = Number(d.account_balance || 10000);
  const rPct = Number(d.risk_pct || 1.0);
  const riskTarget = bal * (rPct / 100.0);
  let lots = Number(d.quantity_override_lots || 0);
  if (!(lots > 0) && riskPrice > 0) {{
    const rawLots = riskTarget / (riskPrice * cs);
    const step = SPEC.lot_step || 0.01;
    lots = Math.max(SPEC.min_lot || 0.01, Math.min(SPEC.max_lot || 100, Math.floor(rawLots / step) * step));
  }}
  const units = lots * cs;
  const riskAmt = Math.max(0, riskPrice) * cs * lots;
  const rewardAmt = Math.max(0, rewardPrice) * cs * lots;
  const rr = riskPrice > 0 ? (rewardPrice / riskPrice) : 0;
  const curClose = CANDLES[Math.max(0, cursor - 1)].c;
  const openPnl = (isLong ? (curClose - d.entry_price) : (d.entry_price - curClose)) * cs * lots;
  return {{
    slPts: Math.round((Math.max(0, riskPrice) / pt) * 10) / 10,
    tpPts: Math.round((Math.max(0, rewardPrice) / pt) * 10) / 10,
    slPct: d.entry_price > 0 ? ((Math.max(0, riskPrice) / d.entry_price) * 100) : 0,
    tpPct: d.entry_price > 0 ? ((Math.max(0, rewardPrice) / d.entry_price) * 100) : 0,
    rr, lots, units, riskAmt, rewardAmt, openPnl,
  }};
}}

function syncToolButtons() {{
  btnLongTool.classList.toggle("active", placeMode === "long");
  btnShortTool.classList.toggle("active", placeMode === "short");
  const sel = posDrawings.find((p) => p.drawing_id === selectedPosId);
  btnLockPos.textContent = sel && sel.locked ? "🔒 Locked" : "🔓 Lock";
}}

loadPosDrawings();
syncToolButtons();

btnLongTool.onclick = () => {{
  placeMode = placeMode === "long" ? null : "long";
  cutMode = false; btnCut.classList.remove("active"); canvas.classList.remove("cut-mode");
  cutHint.textContent = placeMode ? "LONG TOOL: Click chart to place Long Position" : "";
  syncToolButtons();
}};
btnShortTool.onclick = () => {{
  placeMode = placeMode === "short" ? null : "short";
  cutMode = false; btnCut.classList.remove("active"); canvas.classList.remove("cut-mode");
  cutHint.textContent = placeMode ? "SHORT TOOL: Click chart to place Short Position" : "";
  syncToolButtons();
}};
btnLockPos.onclick = () => {{
  const sel = posDrawings.find((p) => p.drawing_id === selectedPosId);
  if (!sel) return;
  sel.locked = !sel.locked;
  savePosDrawings(); syncToolButtons(); draw();
}};
btnDupPos.onclick = () => {{
  const sel = posDrawings.find((p) => p.drawing_id === selectedPosId);
  if (!sel) return;
  const copy = JSON.parse(JSON.stringify(sel));
  copy.drawing_id = "pos_" + Math.random().toString(16).slice(2, 10);
  copy.locked = false;
  const span = Math.max(3600, sel.end_ts - sel.entry_ts);
  copy.entry_ts = sel.entry_ts + Math.round(span * 0.25);
  copy.end_ts = copy.entry_ts + span;
  posDrawings.push(copy);
  selectedPosId = copy.drawing_id;
  savePosDrawings(); syncToolButtons(); draw();
}};
btnResetPos.onclick = () => {{
  const sel = posDrawings.find((p) => p.drawing_id === selectedPosId);
  if (!sel || sel.locked) return;
  const step = Math.max(SPEC.point_size * 50, sel.entry_price * 0.004);
  if (sel.direction === "long") {{
    sel.stop_loss = sel.entry_price - step;
    sel.take_profit = sel.entry_price + step * 2.5;
  }} else {{
    sel.stop_loss = sel.entry_price + step;
    sel.take_profit = sel.entry_price - step * 2.5;
  }}
  savePosDrawings(); draw();
}};
btnDelPos.onclick = () => {{
  if (!selectedPosId) return;
  posDrawings = posDrawings.filter((p) => p.drawing_id !== selectedPosId);
  selectedPosId = posDrawings.length > 0 ? posDrawings[0].drawing_id : null;
  savePosDrawings(); syncToolButtons(); draw();
}};

btnCut.onclick = () => {{
  cutMode = !cutMode;
  placeMode = null;
  btnCut.classList.toggle("active", cutMode);
  canvas.classList.toggle("cut-mode", cutMode);
  cutHint.textContent = cutMode ? "CUT MODE ACTIVE: Click any candle to rewind/jump replay there" : "";
  syncToolButtons();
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
  const x = e.clientX - rect.left;
  const priceAxisW = 78;
  const plotLeft = ySide === "left" ? priceAxisW : 0;
  const plotRight = ySide === "left" ? rect.width : rect.width - priceAxisW;
  const plotW = Math.max(200, rect.width - priceAxisW);

  // Wheel on Y-axis strip: independent Y-axis vertical zoom
  if ((ySide === "right" && x > plotRight) || (ySide === "left" && x < plotLeft)) {{
    if (yLocked) return;
    const curMin = yAutoScale ? lastScale.minP : manualMinP;
    const curMax = yAutoScale ? lastScale.maxP : manualMaxP;
    const mid = (curMin + curMax) * 0.5;
    const factor = e.deltaY < 0 ? 0.86 : 1.16;
    const half = Math.max((curMax - curMin) * 0.5 * factor, 1e-6);
    yAutoScale = false;
    manualMinP = mid - half;
    manualMaxP = mid + half;
    syncAxisButtons();
    draw();
    return;
  }}

  // Wheel on chart plot: independent X-axis horizontal zoom (leaves Y-axis untouched)
  const localX = Math.min(plotW, Math.max(0, x - plotLeft));
  const distFromRight = (plotW - localX) / barWidth;
  const anchorIdx = viewRight - distFromRight;
  const factor = e.deltaY < 0 ? 1.15 : 0.87;
  barWidth = Math.max(2, Math.min(45, barWidth * factor));
  viewRight = anchorIdx + (plotW - localX) / barWidth;
  xAutoScale = false;
  syncAxisButtons();
  draw();
}}, {{ passive: false }});

function hitTestPos(x, y) {{
  const {{ minP, maxP, plotH, plotLeft, plotW }} = lastScale;
  const priceToY = (p) => plotH * (1 - (p - minP) / (maxP - minP));
  const idxToX = (i) => plotLeft + plotW - (viewRight - i) * barWidth + barWidth * 0.5;
  for (let k = posDrawings.length - 1; k >= 0; k--) {{
    const d = posDrawings[k];
    const i0 = findIndexAtOrBeforeTs(d.entry_ts);
    const i1 = Math.max(i0 + 2, findIndexAtOrBeforeTs(d.end_ts));
    const x0 = idxToX(i0);
    const x1 = idxToX(i1);
    if (x < x0 - 8 || x > x1 + 8) continue;
    const yEnt = priceToY(d.entry_price);
    const ySl = priceToY(d.stop_loss);
    const yTp = priceToY(d.take_profit);
    if (Math.abs(y - yTp) <= 8) return {{ id: d.drawing_id, mode: "tp" }};
    if (Math.abs(y - ySl) <= 8) return {{ id: d.drawing_id, mode: "sl" }};
    if (Math.abs(y - yEnt) <= 8) return {{ id: d.drawing_id, mode: "entry" }};
    if (Math.abs(x - x1) <= 8 && y >= Math.min(yTp, ySl) && y <= Math.max(yTp, ySl)) return {{ id: d.drawing_id, mode: "right" }};
    if (y >= Math.min(yTp, ySl) && y <= Math.max(yTp, ySl)) return {{ id: d.drawing_id, mode: "move" }};
  }}
  return null;
}}

// ── TradingView Left-Side Drawing Tools Engine (Trend Line Tools & Shape Tools) ──
const DRAW_STORE_KEY = "trl_free_drawings_" + PAYLOAD.symbol;
const TREND_TOOLS = new Set(["trend_line", "horizontal_line", "vertical_line", "ray", "extended_line", "horizontal_ray"]);
const SHAPE_TOOLS = new Set(["rectangle", "ellipse", "triangle", "polyline", "brush"]);

const btnCursorTool = document.getElementById("btnCursorTool");
const grpTrendBtn = document.getElementById("grpTrendBtn");
const grpShapeBtn = document.getElementById("grpShapeBtn");
const flyTrend = document.getElementById("flyTrend");
const flyShape = document.getElementById("flyShape");
const drawColorInput = document.getElementById("drawColorInput");
const drawWidthSel = document.getElementById("drawWidthSel");
const drawStyleSel = document.getElementById("drawStyleSel");
const btnDrawUndo = document.getElementById("btnDrawUndo");
const btnDrawRedo = document.getElementById("btnDrawRedo");
const btnDrawDup = document.getElementById("btnDrawDup");
const btnDrawDel = document.getElementById("btnDrawDel");

let activeDrawTool = null; // null = Cursor / Select mode
let freeDrawings = [];
let selectedDrawId = null;
let draftDraw = null;
let drawDrag = null; // {{ id, mode: "vertex"|"move", vIdx, startX, startY, origPts, origIdx0List }}
let drawUndoStack = [];
let drawRedoStack = [];

function loadFreeDrawings() {{
  try {{
    if (window.parent && window.parent !== window && window.parent.__trlFreeDrawings && window.parent.__trlFreeDrawings[DRAW_STORE_KEY]) {{
      freeDrawings = JSON.parse(JSON.stringify(window.parent.__trlFreeDrawings[DRAW_STORE_KEY]));
      return;
    }}
  }} catch (e) {{}}
  try {{
    const raw = window.localStorage.getItem(DRAW_STORE_KEY);
    if (raw) freeDrawings = JSON.parse(raw);
  }} catch (e) {{}}
}}

function persistFreeDrawings() {{
  try {{
    if (window.parent && window.parent !== window) {{
      window.parent.__trlFreeDrawings = window.parent.__trlFreeDrawings || {{}};
      window.parent.__trlFreeDrawings[DRAW_STORE_KEY] = JSON.parse(JSON.stringify(freeDrawings));
    }}
  }} catch (e) {{}}
  try {{
    window.localStorage.setItem(DRAW_STORE_KEY, JSON.stringify(freeDrawings));
  }} catch (e) {{}}
}}

function snapshotUndo() {{
  drawUndoStack.push(JSON.stringify(freeDrawings));
  if (drawUndoStack.length > 50) drawUndoStack.shift();
  drawRedoStack = [];
}}

function syncDrawToolbar() {{
  btnCursorTool.classList.toggle("active", !activeDrawTool);
  grpTrendBtn.classList.toggle("active", activeDrawTool && TREND_TOOLS.has(activeDrawTool));
  grpShapeBtn.classList.toggle("active", activeDrawTool && SHAPE_TOOLS.has(activeDrawTool));
  document.querySelectorAll(".tv-flyout-item").forEach((el) => {{
    el.classList.toggle("active", el.getAttribute("data-tool") === activeDrawTool);
  }});
  const sel = freeDrawings.find((d) => d.id === selectedDrawId);
  if (sel) {{
    drawColorInput.value = sel.color || "#38BDF8";
    drawWidthSel.value = String(sel.width || 2);
    drawStyleSel.value = sel.style || "solid";
  }}
}}

loadFreeDrawings();
syncDrawToolbar();

btnCursorTool.onclick = () => {{
  activeDrawTool = null;
  draftDraw = null;
  flyTrend.classList.remove("open");
  flyShape.classList.remove("open");
  cutHint.textContent = "";
  syncDrawToolbar();
  draw();
}};
grpTrendBtn.onclick = (e) => {{
  e.stopPropagation();
  const willOpen = !flyTrend.classList.contains("open");
  flyShape.classList.remove("open");
  flyTrend.classList.toggle("open", willOpen);
}};
grpShapeBtn.onclick = (e) => {{
  e.stopPropagation();
  const willOpen = !flyShape.classList.contains("open");
  flyTrend.classList.remove("open");
  flyShape.classList.toggle("open", willOpen);
}};
document.querySelectorAll(".tv-flyout-item").forEach((btn) => {{
  btn.onclick = (e) => {{
    e.stopPropagation();
    activeDrawTool = btn.getAttribute("data-tool");
    draftDraw = null;
    placeMode = null;
    cutMode = false;
    btnCut.classList.remove("active");
    canvas.classList.remove("cut-mode");
    flyTrend.classList.remove("open");
    flyShape.classList.remove("open");
    cutHint.textContent = "DRAW MODE: " + activeDrawTool.replace(/_/g, " ").toUpperCase() + (activeDrawTool === "polyline" ? " (Double-click to finish)" : "");
    syncToolButtons();
    syncDrawToolbar();
  }};
}});
window.addEventListener("click", () => {{
  flyTrend.classList.remove("open");
  flyShape.classList.remove("open");
}});

function applyStyleToSelected() {{
  const sel = freeDrawings.find((d) => d.id === selectedDrawId);
  if (!sel) return;
  snapshotUndo();
  sel.color = drawColorInput.value;
  sel.width = Number(drawWidthSel.value) || 2;
  sel.style = drawStyleSel.value;
  persistFreeDrawings();
  draw();
}}
drawColorInput.oninput = applyStyleToSelected;
drawWidthSel.onchange = applyStyleToSelected;
drawStyleSel.onchange = applyStyleToSelected;

btnDrawUndo.onclick = () => {{
  if (drawUndoStack.length === 0) return;
  drawRedoStack.push(JSON.stringify(freeDrawings));
  freeDrawings = JSON.parse(drawUndoStack.pop());
  if (!freeDrawings.find((d) => d.id === selectedDrawId)) selectedDrawId = null;
  persistFreeDrawings();
  syncDrawToolbar();
  draw();
}};
btnDrawRedo.onclick = () => {{
  if (drawRedoStack.length === 0) return;
  drawUndoStack.push(JSON.stringify(freeDrawings));
  freeDrawings = JSON.parse(drawRedoStack.pop());
  if (!freeDrawings.find((d) => d.id === selectedDrawId)) selectedDrawId = null;
  persistFreeDrawings();
  syncDrawToolbar();
  draw();
}};
btnDrawDup.onclick = () => {{
  const sel = freeDrawings.find((d) => d.id === selectedDrawId);
  if (!sel) return;
  snapshotUndo();
  const copy = JSON.parse(JSON.stringify(sel));
  copy.id = "drw_" + Math.random().toString(16).slice(2, 10);
  const priceShift = (lastScale.maxP - lastScale.minP) * 0.03;
  copy.points = copy.points.map((pt) => ({{ ts: pt.ts, price: Number((pt.price + priceShift).toFixed(DEC)) }}));
  freeDrawings.push(copy);
  selectedDrawId = copy.id;
  persistFreeDrawings();
  syncDrawToolbar();
  draw();
}};
btnDrawDel.onclick = () => {{
  if (!selectedDrawId) return;
  snapshotUndo();
  freeDrawings = freeDrawings.filter((d) => d.id !== selectedDrawId);
  selectedDrawId = null;
  persistFreeDrawings();
  syncDrawToolbar();
  draw();
}};

function ptToScreen(pt) {{
  const idx = findIndexAtOrBeforeTs(pt.ts);
  const x = lastScale.plotLeft + lastScale.plotW - (viewRight - idx) * barWidth + barWidth * 0.5;
  const y = lastScale.plotH * (1 - (pt.price - lastScale.minP) / (lastScale.maxP - lastScale.minP));
  return {{ x, y }};
}}

function screenToPt(x, y) {{
  const plotRight = lastScale.plotLeft + lastScale.plotW;
  const rawIdx = Math.floor(viewRight - (plotRight - x) / barWidth);
  const idx = Math.max(0, Math.min(N - 1, rawIdx));
  const price = lastScale.minP + (1 - y / lastScale.plotH) * (lastScale.maxP - lastScale.minP);
  return {{ ts: CANDLES[idx].ts, price: Number(price.toFixed(DEC)) }};
}}

function distPointToSegment(px, py, x1, y1, x2, y2) {{
  const dx = x2 - x1;
  const dy = y2 - y1;
  const l2 = dx * dx + dy * dy;
  if (l2 === 0) return Math.hypot(px - x1, py - y1);
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / l2));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}}

function hitTestFreeDrawing(x, y) {{
  const plotRight = lastScale.plotLeft + lastScale.plotW;
  for (let k = freeDrawings.length - 1; k >= 0; k--) {{
    const d = freeDrawings[k];
    const pts = d.points.map(ptToScreen);
    if (d.type !== "brush") {{
      for (let v = 0; v < pts.length; v++) {{
        if (Math.hypot(x - pts[v].x, y - pts[v].y) <= 8) return {{ id: d.id, mode: "vertex", vIdx: v }};
      }}
    }}
    if (d.type === "horizontal_line" && Math.abs(y - pts[0].y) <= 7) return {{ id: d.id, mode: "move" }};
    if (d.type === "vertical_line" && Math.abs(x - pts[0].x) <= 7) return {{ id: d.id, mode: "move" }};
    if (d.type === "horizontal_ray" && x >= pts[0].x - 6 && Math.abs(y - pts[0].y) <= 7) return {{ id: d.id, mode: "move" }};
    if ((d.type === "trend_line" || d.type === "ray" || d.type === "extended_line") && pts.length >= 2) {{
      if (d.type === "trend_line" && distPointToSegment(x, y, pts[0].x, pts[0].y, pts[1].x, pts[1].y) <= 7) return {{ id: d.id, mode: "move" }};
      if (d.type === "ray" || d.type === "extended_line") {{
        const dx = pts[1].x - pts[0].x;
        const dy = pts[1].y - pts[0].y;
        const ext = 2000;
        const ax = d.type === "extended_line" ? pts[0].x - dx * ext : pts[0].x;
        const ay = d.type === "extended_line" ? pts[0].y - dy * ext : pts[0].y;
        const bx = pts[0].x + dx * ext;
        const by = pts[0].y + dy * ext;
        if (distPointToSegment(x, y, ax, ay, bx, by) <= 7) return {{ id: d.id, mode: "move" }};
      }}
    }}
    if (d.type === "rectangle" && pts.length >= 2) {{
      const minX = Math.min(pts[0].x, pts[1].x), maxX = Math.max(pts[0].x, pts[1].x);
      const minY = Math.min(pts[0].y, pts[1].y), maxY = Math.max(pts[0].y, pts[1].y);
      if (x >= minX - 6 && x <= maxX + 6 && y >= minY - 6 && y <= maxY + 6) return {{ id: d.id, mode: "move" }};
    }}
    if (d.type === "ellipse" && pts.length >= 2) {{
      const cx = (pts[0].x + pts[1].x) * 0.5, cy = (pts[0].y + pts[1].y) * 0.5;
      const rx = Math.max(8, Math.abs(pts[1].x - pts[0].x) * 0.5), ry = Math.max(8, Math.abs(pts[1].y - pts[0].y) * 0.5);
      const norm = ((x - cx) * (x - cx)) / (rx * rx) + ((y - cy) * (y - cy)) / (ry * ry);
      if (norm <= 1.25) return {{ id: d.id, mode: "move" }};
    }}
    if ((d.type === "triangle" || d.type === "polyline" || d.type === "brush") && pts.length >= 2) {{
      for (let i = 0; i < pts.length - 1; i++) {{
        if (distPointToSegment(x, y, pts[i].x, pts[i].y, pts[i + 1].x, pts[i + 1].y) <= 8) return {{ id: d.id, mode: "move" }};
      }}
      if (d.type === "triangle" && pts.length === 3 && distPointToSegment(x, y, pts[2].x, pts[2].y, pts[0].x, pts[0].y) <= 8) return {{ id: d.id, mode: "move" }};
    }}
  }}
  return null;
}}

canvas.addEventListener("dblclick", () => {{
  if (draftDraw && draftDraw.type === "polyline" && draftDraw.points.length >= 2) {{
    snapshotUndo();
    freeDrawings.push(draftDraw);
    selectedDrawId = draftDraw.id;
    draftDraw = null;
    activeDrawTool = null;
    cutHint.textContent = "";
    persistFreeDrawings();
    syncDrawToolbar();
    draw();
  }}
}});

canvas.addEventListener("mousedown", (e) => {{
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const priceAxisW = 78;
  const plotLeft = ySide === "left" ? priceAxisW : 0;
  const plotRight = ySide === "left" ? rect.width : rect.width - priceAxisW;
  const plotW = Math.max(200, rect.width - priceAxisW);
  const inPlot = x >= plotLeft && x <= plotRight && y <= lastScale.plotH;
  const yToPrice = (yy) => lastScale.minP + (1 - yy / lastScale.plotH) * (lastScale.maxP - lastScale.minP);

  // Active Left-Toolbar Drawing Creation
  if (activeDrawTool && inPlot) {{
    const pt = screenToPt(x, y);
    if (activeDrawTool === "horizontal_line" || activeDrawTool === "vertical_line" || activeDrawTool === "horizontal_ray") {{
      snapshotUndo();
      const obj = {{ id: "drw_" + Math.random().toString(16).slice(2, 10), type: activeDrawTool, points: [pt], color: drawColorInput.value, width: Number(drawWidthSel.value) || 2, style: drawStyleSel.value }};
      freeDrawings.push(obj);
      selectedDrawId = obj.id;
      activeDrawTool = null;
      cutHint.textContent = "";
      persistFreeDrawings();
      syncDrawToolbar();
      draw();
      return;
    }}
    if (activeDrawTool === "brush") {{
      draftDraw = {{ id: "drw_" + Math.random().toString(16).slice(2, 10), type: "brush", points: [pt], color: drawColorInput.value, width: Number(drawWidthSel.value) || 2, style: drawStyleSel.value }};
      draw();
      return;
    }}
    if (activeDrawTool === "polyline") {{
      if (!draftDraw) {{
        draftDraw = {{ id: "drw_" + Math.random().toString(16).slice(2, 10), type: "polyline", points: [pt], color: drawColorInput.value, width: Number(drawWidthSel.value) || 2, style: drawStyleSel.value }};
      }} else {{
        draftDraw.points.push(pt);
      }}
      draw();
      return;
    }}
    if (activeDrawTool === "triangle") {{
      if (!draftDraw) {{
        draftDraw = {{ id: "drw_" + Math.random().toString(16).slice(2, 10), type: "triangle", points: [pt], color: drawColorInput.value, width: Number(drawWidthSel.value) || 2, style: drawStyleSel.value }};
      }} else if (draftDraw.points.length < 2) {{
        draftDraw.points.push(pt);
      }} else {{
        draftDraw.points.push(pt);
        snapshotUndo();
        freeDrawings.push(draftDraw);
        selectedDrawId = draftDraw.id;
        draftDraw = null;
        activeDrawTool = null;
        cutHint.textContent = "";
        persistFreeDrawings();
        syncDrawToolbar();
      }}
      draw();
      return;
    }}
    // 2-point tools: trend_line, ray, extended_line, rectangle, ellipse
    if (!draftDraw) {{
      draftDraw = {{ id: "drw_" + Math.random().toString(16).slice(2, 10), type: activeDrawTool, points: [pt, pt], color: drawColorInput.value, width: Number(drawWidthSel.value) || 2, style: drawStyleSel.value }};
    }} else {{
      draftDraw.points[1] = pt;
      snapshotUndo();
      freeDrawings.push(draftDraw);
      selectedDrawId = draftDraw.id;
      draftDraw = null;
      activeDrawTool = null;
      cutHint.textContent = "";
      persistFreeDrawings();
      syncDrawToolbar();
    }}
    draw();
    return;
  }}

  // Drag on Y-axis strip -> independent vertical Y-axis zoom
  if (!inPlot && y <= lastScale.plotH && !yLocked) {{
    yAxisDrag = true;
    dragStartY = y;
    dragStartMinP = yAutoScale ? lastScale.minP : manualMinP;
    dragStartMaxP = yAutoScale ? lastScale.maxP : manualMaxP;
    yAutoScale = false;
    syncAxisButtons();
    return;
  }}

  if (cutMode && inPlot) {{
    const idx = Math.floor(viewRight - (plotRight - x) / barWidth);
    const clamped = Math.max(1, Math.min(N, idx + 1));
    stopPlay();
    setCursor(clamped, false);
    cutMode = false;
    btnCut.classList.remove("active");
    canvas.classList.remove("cut-mode");
    cutHint.textContent = "";
    return;
  }}

  if (placeMode && inPlot) {{
    const rawIdx = Math.floor(viewRight - (plotRight - x) / barWidth);
    const i0 = Math.max(0, Math.min(cursor - 1, rawIdx));
    const i1 = Math.min(N - 1, i0 + 12);
    const entPrice = yToPrice(y);
    const riskSpan = Math.max(SPEC.point_size * 50, (lastScale.maxP - lastScale.minP) * 0.14);
    const newPos = {{
      drawing_id: "pos_" + Math.random().toString(16).slice(2, 10),
      symbol: PAYLOAD.symbol,
      direction: placeMode,
      entry_ts: CANDLES[i0].ts,
      end_ts: CANDLES[i1].ts > CANDLES[i0].ts ? CANDLES[i1].ts : CANDLES[i0].ts + 3600 * 12,
      entry_price: Number(entPrice.toFixed(DEC)),
      stop_loss: Number((placeMode === "long" ? entPrice - riskSpan : entPrice + riskSpan).toFixed(DEC)),
      take_profit: Number((placeMode === "long" ? entPrice + riskSpan * 2.2 : entPrice - riskSpan * 2.2).toFixed(DEC)),
      account_balance: 10000,
      risk_pct: 1.0,
      account_currency: "USD",
      quantity_override_lots: null,
      locked: false,
    }};
    posDrawings.push(newPos);
    selectedPosId = newPos.drawing_id;
    placeMode = null;
    cutHint.textContent = "";
    savePosDrawings(); syncToolButtons(); draw();
    return;
  }}

  const hitFree = inPlot ? hitTestFreeDrawing(x, y) : null;
  if (hitFree) {{
    selectedDrawId = hitFree.id;
    syncDrawToolbar();
    const d = freeDrawings.find((item) => item.id === hitFree.id);
    if (d) {{
      snapshotUndo();
      drawDrag = {{
        id: hitFree.id,
        mode: hitFree.mode,
        vIdx: hitFree.vIdx || 0,
        startX: x,
        startY: y,
        origPts: JSON.parse(JSON.stringify(d.points)),
        origIdxList: d.points.map((pt) => findIndexAtOrBeforeTs(pt.ts)),
      }};
    }}
    draw();
    return;
  }}

  const hit = inPlot ? hitTestPos(x, y) : null;
  if (hit) {{
    selectedPosId = hit.id;
    syncToolButtons();
    const d = posDrawings.find((p) => p.drawing_id === hit.id);
    if (d && !d.locked) {{
      posDrag = {{
        id: hit.id,
        mode: hit.mode,
        startX: x,
        startY: y,
        orig: JSON.parse(JSON.stringify(d)),
        origIdx0: findIndexAtOrBeforeTs(d.entry_ts),
        origIdx1: Math.max(findIndexAtOrBeforeTs(d.entry_ts) + 2, findIndexAtOrBeforeTs(d.end_ts)),
      }};
    }}
    draw();
    return;
  }}

  dragging = true;
  dragStartX = e.clientX;
  dragStartY = y;
  dragStartRight = viewRight;
  dragStartMinP = yAutoScale ? lastScale.minP : manualMinP;
  dragStartMaxP = yAutoScale ? lastScale.maxP : manualMaxP;
}});

window.addEventListener("mouseup", () => {{
  if (draftDraw && draftDraw.type === "brush" && draftDraw.points.length >= 2) {{
    snapshotUndo();
    freeDrawings.push(draftDraw);
    selectedDrawId = draftDraw.id;
    draftDraw = null;
    activeDrawTool = null;
    cutHint.textContent = "";
    persistFreeDrawings();
    syncDrawToolbar();
    draw();
  }}
  if (drawDrag) {{
    persistFreeDrawings();
    drawDrag = null;
  }}
  if (posDrag) {{
    savePosDrawings();
    posDrag = null;
  }}
  dragging = false;
  yAxisDrag = false;
}});
window.addEventListener("mousemove", (e) => {{
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;

  if (draftDraw && draftDraw.type === "brush") {{
    const pt = screenToPt(x, y);
    const last = draftDraw.points[draftDraw.points.length - 1];
    if (!last || last.ts !== pt.ts || Math.abs(last.price - pt.price) > (lastScale.maxP - lastScale.minP) * 0.002) {{
      draftDraw.points.push(pt);
      draw();
    }}
    return;
  }}
  if (draftDraw && draftDraw.type !== "polyline" && draftDraw.type !== "triangle") {{
    draftDraw.points[1] = screenToPt(x, y);
    draw();
  }}

  if (drawDrag) {{
    const d = freeDrawings.find((item) => item.id === drawDrag.id);
    if (d) {{
      const dp = ((drawDrag.startY - y) / lastScale.plotH) * (lastScale.maxP - lastScale.minP);
      const dBars = Math.round((x - drawDrag.startX) / barWidth);
      if (drawDrag.mode === "vertex") {{
        d.points[drawDrag.vIdx] = screenToPt(x, y);
      }} else {{
        d.points = drawDrag.origPts.map((pt, idx) => {{
          const newI = Math.max(0, Math.min(N - 1, drawDrag.origIdxList[idx] + dBars));
          return {{ ts: CANDLES[newI].ts, price: Number((pt.price + dp).toFixed(DEC)) }};
        }});
      }}
      draw();
      return;
    }}
  }}

  if (yAxisDrag) {{
    const dy = y - dragStartY;
    const mid = (dragStartMinP + dragStartMaxP) * 0.5;
    const factor = Math.max(0.2, Math.min(5.0, Math.exp(dy * 0.008)));
    const half = Math.max((dragStartMaxP - dragStartMinP) * 0.5 * factor, 1e-6);
    manualMinP = mid - half;
    manualMaxP = mid + half;
    draw();
    return;
  }}

  if (posDrag) {{
    const d = posDrawings.find((p) => p.drawing_id === posDrag.id);
    if (d) {{
      const dp = ((posDrag.startY - y) / lastScale.plotH) * (lastScale.maxP - lastScale.minP);
      const minGap = Math.max(SPEC.point_size || 0.0001, (lastScale.maxP - lastScale.minP) * 0.01);
      const isLong = d.direction === "long";
      if (posDrag.mode === "tp") {{
        const nextTp = posDrag.orig.take_profit + dp;
        d.take_profit = Number((isLong ? Math.max(d.entry_price + minGap, nextTp) : Math.min(d.entry_price - minGap, nextTp)).toFixed(DEC));
      }} else if (posDrag.mode === "sl") {{
        const nextSl = posDrag.orig.stop_loss + dp;
        d.stop_loss = Number((isLong ? Math.min(d.entry_price - minGap, nextSl) : Math.max(d.entry_price + minGap, nextSl)).toFixed(DEC));
      }} else if (posDrag.mode === "entry") {{
        const nextEnt = posDrag.orig.entry_price + dp;
        if (isLong && nextEnt > d.stop_loss + minGap && nextEnt < d.take_profit - minGap) d.entry_price = Number(nextEnt.toFixed(DEC));
        if (!isLong && nextEnt < d.stop_loss - minGap && nextEnt > d.take_profit + minGap) d.entry_price = Number(nextEnt.toFixed(DEC));
      }} else if (posDrag.mode === "right") {{
        const dBars = Math.round((x - posDrag.startX) / barWidth);
        const newI1 = Math.max(posDrag.origIdx0 + 2, Math.min(N - 1, posDrag.origIdx1 + dBars));
        d.end_ts = CANDLES[newI1].ts;
      }} else if (posDrag.mode === "move") {{
        const dBars = Math.round((x - posDrag.startX) / barWidth);
        const span = posDrag.origIdx1 - posDrag.origIdx0;
        const newI0 = Math.max(0, Math.min(N - 1 - span, posDrag.origIdx0 + dBars));
        const newI1 = Math.min(N - 1, newI0 + span);
        d.entry_ts = CANDLES[newI0].ts;
        d.end_ts = CANDLES[newI1].ts;
        d.entry_price = Number((posDrag.orig.entry_price + dp).toFixed(DEC));
        d.stop_loss = Number((posDrag.orig.stop_loss + dp).toFixed(DEC));
        d.take_profit = Number((posDrag.orig.take_profit + dp).toFixed(DEC));
      }}
      draw();
      return;
    }}
  }}

  if (dragging) {{
    const dx = e.clientX - dragStartX;
    viewRight = dragStartRight - dx / barWidth;
    if (Math.abs(dx) > 2 && xAutoScale) {{
      xAutoScale = false;
      syncAxisButtons();
    }}
    if (!yAutoScale && !yLocked) {{
      const dp = ((y - dragStartY) / lastScale.plotH) * (dragStartMaxP - dragStartMinP);
      manualMinP = dragStartMinP + dp;
      manualMaxP = dragStartMaxP + dp;
    }}
    draw();
    return;
  }}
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
  const priceAxisW = 78;
  const bottomAxisH = 26;
  const plotLeft = ySide === "left" ? priceAxisW : 0;
  const plotW = W - priceAxisW;
  const plotRight = plotLeft + plotW;
  const axisX = ySide === "left" ? 0 : plotW;
  const plotH = H - bottomAxisH;

  ctx.fillStyle = "#1E2028";
  ctx.fillRect(0, 0, W, H);

  const visibleCount = plotW / barWidth;
  const leftFloat = viewRight - visibleCount;
  const startIdx = Math.max(0, Math.floor(leftFloat));
  const endIdx = Math.min(cursor - 1, Math.ceil(viewRight));

  const idxToX = (i) => plotLeft + plotW - (viewRight - i) * barWidth + barWidth * 0.5;

  // Determine Y price scale (independent Y-axis Auto Scale vs Manual Scale)
  let minP = Infinity, maxP = -Infinity, maxV = 0;
  for (let i = startIdx; i <= endIdx; i++) {{
    const c = CANDLES[i];
    if (c.l < minP) minP = c.l;
    if (c.h > maxP) maxP = c.h;
    if (c.v > maxV) maxV = c.v;
  }}
  if (yAutoScale) {{
    if (TRADE && (cursor - 1) >= TRADE.entry_idx && TRADE.entry_idx <= endIdx && TRADE.exit_idx >= startIdx) {{
      if (TRADE.stop_loss !== null) {{ minP = Math.min(minP, TRADE.stop_loss); maxP = Math.max(maxP, TRADE.stop_loss); }}
      if (TRADE.take_profit !== null) {{ minP = Math.min(minP, TRADE.take_profit); maxP = Math.max(maxP, TRADE.take_profit); }}
    }}
    if (!isFinite(minP) || !isFinite(maxP)) {{ minP = 0; maxP = 1; }}
    const pad = Math.max((maxP - minP) * 0.12, 1e-5);
    minP -= pad; maxP += pad;
  }} else if (manualMinP !== null && manualMaxP !== null && manualMaxP > manualMinP) {{
    minP = manualMinP;
    maxP = manualMaxP;
  }} else {{
    if (!isFinite(minP) || !isFinite(maxP)) {{ minP = 0; maxP = 1; }}
    const pad = Math.max((maxP - minP) * 0.12, 1e-5);
    minP -= pad; maxP += pad;
  }}

  const priceToY = (p) => plotH * (1 - (p - minP) / (maxP - minP));
  const yToPrice = (y) => minP + (1 - y / plotH) * (maxP - minP);
  lastScale = {{ minP, maxP, plotH, plotW, plotLeft }};
  if (document.activeElement !== yMinInput && document.activeElement !== yMaxInput) {{
    yMinInput.value = minP.toFixed(DEC);
    yMaxInput.value = maxP.toFixed(DEC);
  }}

  ctx.save();
  ctx.beginPath();
  ctx.rect(plotLeft, 0, plotW, plotH);
  ctx.clip();

  // Horizontal grid lines at nice instrument-adapted price intervals
  const priceStep = nicePriceStep(maxP - minP, Math.max(4, Math.floor(plotH / 55)));
  const firstTick = Math.ceil(minP / priceStep) * priceStep;
  ctx.strokeStyle = "#2A2C37";
  ctx.lineWidth = 1;
  for (let p = firstTick; p <= maxP; p += priceStep) {{
    const gy = priceToY(p);
    if (gy >= 2 && gy <= plotH - 2) {{
      ctx.beginPath(); ctx.moveTo(plotLeft, gy); ctx.lineTo(plotRight, gy); ctx.stroke();
    }}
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

  // Interactive Long / Short Position Drawings (anchored to market timestamps & prices)
  for (const d of posDrawings) {{
    const i0 = findIndexAtOrBeforeTs(d.entry_ts);
    const i1 = Math.max(i0 + 2, findIndexAtOrBeforeTs(d.end_ts));
    const x0 = idxToX(i0);
    const x1 = Math.max(x0 + 40, idxToX(i1));
    const wBox = x1 - x0;
    const yEnt = priceToY(d.entry_price);
    const yTp = priceToY(d.take_profit);
    const ySl = priceToY(d.stop_loss);
    const isSel = d.drawing_id === selectedPosId;
    const m = computeJsPosMetrics(d);

    // Green Take Profit zone
    ctx.fillStyle = isSel ? "rgba(22, 163, 74, 0.24)" : "rgba(22, 163, 74, 0.16)";
    ctx.fillRect(x0, Math.min(yEnt, yTp), wBox, Math.abs(yTp - yEnt));
    ctx.strokeStyle = "#16A34A";
    ctx.lineWidth = isSel ? 1.8 : 1.2;
    ctx.strokeRect(x0, Math.min(yEnt, yTp), wBox, Math.abs(yTp - yEnt));

    // Red Stop Loss zone
    ctx.fillStyle = isSel ? "rgba(239, 68, 68, 0.24)" : "rgba(239, 68, 68, 0.16)";
    ctx.fillRect(x0, Math.min(yEnt, ySl), wBox, Math.abs(ySl - yEnt));
    ctx.strokeStyle = "#EF4444";
    ctx.lineWidth = isSel ? 1.8 : 1.2;
    ctx.strokeRect(x0, Math.min(yEnt, ySl), wBox, Math.abs(ySl - yEnt));

    // Entry line
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(x0, yEnt); ctx.lineTo(x1, yEnt); ctx.stroke();

    // Target, Stop & Center info labels
    const tpTxt = `Target: ${{d.take_profit.toFixed(DEC)}} (${{m.tpPts}} pts, ${{m.tpPct.toFixed(2)}}%) · $${{m.rewardAmt.toFixed(2)}}`;
    const slTxt = `Stop: ${{d.stop_loss.toFixed(DEC)}} (${{m.slPts}} pts, ${{m.slPct.toFixed(2)}}%) · -$${{m.riskAmt.toFixed(2)}}`;
    const ctrTxt = `${{d.direction.toUpperCase()}} · Open P&L: ${{m.openPnl >= 0 ? "+" : ""}}$${{m.openPnl.toFixed(2)}} · Qty: ${{m.lots.toFixed(2)}} · R:R ${{m.rr.toFixed(2)}}`;

    ctx.font = "600 10px ui-monospace, monospace";
    ctx.textAlign = "left";
    const tpLabelY = d.direction === "long" ? Math.max(14, yTp - 5) : Math.min(plotH - 6, yTp + 13);
    const slLabelY = d.direction === "long" ? Math.min(plotH - 6, ySl + 13) : Math.max(14, ySl - 5);

    ctx.fillStyle = "rgba(22, 163, 74, 0.92)";
    ctx.fillRect(x0, tpLabelY - 11, Math.min(wBox + 140, ctx.measureText(tpTxt).width + 10), 14);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(tpTxt, x0 + 4, tpLabelY - 1);

    ctx.fillStyle = "rgba(239, 68, 68, 0.92)";
    ctx.fillRect(x0, slLabelY - 11, Math.min(wBox + 140, ctx.measureText(slTxt).width + 10), 14);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(slTxt, x0 + 4, slLabelY - 1);

    ctx.fillStyle = "rgba(44, 46, 57, 0.92)";
    ctx.fillRect(x0, yEnt - 8, Math.min(wBox + 160, ctx.measureText(ctrTxt).width + 10), 15);
    ctx.strokeStyle = "#565866";
    ctx.strokeRect(x0, yEnt - 8, Math.min(wBox + 160, ctx.measureText(ctrTxt).width + 10), 15);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(ctrTxt, x0 + 4, yEnt + 3);

    // Draggable handles when selected & unlocked
    if (isSel && !d.locked) {{
      for (const [hx, hy, clr] of [[x0 + wBox * 0.5, yTp, "#16A34A"], [x0 + wBox * 0.5, ySl, "#EF4444"], [x0, yEnt, "#FFFFFF"], [x1, yEnt, "#38BDF8"]]) {{
        ctx.fillStyle = clr;
        ctx.beginPath(); ctx.arc(hx, hy, 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#1E2028"; ctx.lineWidth = 1.2; ctx.stroke();
      }}
    }}
  }}

  // Render Left-Toolbar Trend Line & Shape Drawings (market-coordinate anchored)
  function renderFreeDrawing(d, isDraft = false) {{
    if (!d || !d.points || d.points.length === 0) return;
    const pts = d.points.map(ptToScreen);
    const isSel = !isDraft && d.id === selectedDrawId;
    ctx.save();
    ctx.strokeStyle = d.color || "#38BDF8";
    ctx.lineWidth = d.width || 2;
    if (d.style === "dashed") ctx.setLineDash([7, 5]);
    else if (d.style === "dotted") ctx.setLineDash([2, 4]);
    else ctx.setLineDash([]);

    if (d.type === "horizontal_line") {{
      ctx.beginPath(); ctx.moveTo(plotLeft, pts[0].y); ctx.lineTo(plotRight, pts[0].y); ctx.stroke();
    }} else if (d.type === "vertical_line") {{
      ctx.beginPath(); ctx.moveTo(pts[0].x, 0); ctx.lineTo(pts[0].x, plotH); ctx.stroke();
    }} else if (d.type === "horizontal_ray") {{
      ctx.beginPath(); ctx.moveTo(pts[0].x, pts[0].y); ctx.lineTo(plotRight, pts[0].y); ctx.stroke();
    }} else if (d.type === "trend_line" && pts.length >= 2) {{
      ctx.beginPath(); ctx.moveTo(pts[0].x, pts[0].y); ctx.lineTo(pts[1].x, pts[1].y); ctx.stroke();
    }} else if ((d.type === "ray" || d.type === "extended_line") && pts.length >= 2) {{
      const dx = pts[1].x - pts[0].x;
      const dy = pts[1].y - pts[0].y;
      const ext = 2000;
      const ax = d.type === "extended_line" ? pts[0].x - dx * ext : pts[0].x;
      const ay = d.type === "extended_line" ? pts[0].y - dy * ext : pts[0].y;
      const bx = pts[0].x + dx * ext;
      const by = pts[0].y + dy * ext;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
    }} else if (d.type === "rectangle" && pts.length >= 2) {{
      const rx = Math.min(pts[0].x, pts[1].x);
      const ry = Math.min(pts[0].y, pts[1].y);
      const rw = Math.abs(pts[1].x - pts[0].x);
      const rh = Math.abs(pts[1].y - pts[0].y);
      ctx.fillStyle = (d.color || "#38BDF8") + "26";
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeRect(rx, ry, rw, rh);
    }} else if (d.type === "ellipse" && pts.length >= 2) {{
      const cx = (pts[0].x + pts[1].x) * 0.5;
      const cy = (pts[0].y + pts[1].y) * 0.5;
      const rx = Math.max(2, Math.abs(pts[1].x - pts[0].x) * 0.5);
      const ry = Math.max(2, Math.abs(pts[1].y - pts[0].y) * 0.5);
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.fillStyle = (d.color || "#38BDF8") + "26";
      ctx.fill();
      ctx.stroke();
    }} else if (d.type === "triangle") {{
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
      if (pts.length === 3) {{
        ctx.closePath();
        ctx.fillStyle = (d.color || "#38BDF8") + "26";
        ctx.fill();
      }}
      ctx.stroke();
    }} else if ((d.type === "polyline" || d.type === "brush") && pts.length >= 2) {{
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
      ctx.stroke();
    }}

    if (isSel && d.type !== "brush") {{
      ctx.setLineDash([]);
      for (const pt of pts) {{
        ctx.fillStyle = "#FFFFFF";
        ctx.beginPath(); ctx.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#D8125B"; ctx.lineWidth = 1.5; ctx.stroke();
      }}
    }}
    ctx.restore();
  }}
  for (const fd of freeDrawings) renderFreeDrawing(fd, false);
  if (draftDraw) renderFreeDrawing(draftDraw, true);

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
    ctx.beginPath(); ctx.moveTo(plotLeft, yLive); ctx.lineTo(plotRight, yLive); ctx.stroke();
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
    const boxX = Math.max(plotLeft + 12, plotRight - boxW - 10);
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

  // Vertical Price Axis (Right or Left)
  ctx.fillStyle = "#23252E";
  ctx.fillRect(axisX, 0, priceAxisW, plotH);
  ctx.strokeStyle = "#454753";
  const borderX = ySide === "left" ? priceAxisW : plotW;
  ctx.beginPath(); ctx.moveTo(borderX, 0); ctx.lineTo(borderX, plotH); ctx.stroke();
  ctx.fillStyle = "#B8BAC6";
  ctx.font = "11px monospace";
  ctx.textAlign = "left";
  for (let p = firstTick; p <= maxP; p += priceStep) {{
    const gy = priceToY(p);
    if (gy >= 10 && gy <= plotH - 8) {{
      ctx.fillText(p.toFixed(DEC), axisX + 6, gy + 4);
    }}
  }}

  function drawPriceTag(priceVal, bgClr, txtClr) {{
    if (priceVal === null || priceVal === undefined || !isFinite(priceVal)) return;
    const yy = priceToY(priceVal);
    if (yy < 0 || yy > plotH) return;
    ctx.fillStyle = bgClr;
    ctx.fillRect(axisX + 1, yy - 9, priceAxisW - 3, 18);
    ctx.fillStyle = txtClr;
    ctx.font = "bold 11px monospace";
    ctx.textAlign = "left";
    ctx.fillText(Number(priceVal).toFixed(DEC), axisX + 6, yy + 4);
  }}

  // Highlight Entry, SL & TP levels on price axis
  const activePos = posDrawings.find((p) => p.drawing_id === selectedPosId);
  if (activePos) {{
    drawPriceTag(activePos.take_profit, "#16A34A", "#FFFFFF");
    drawPriceTag(activePos.stop_loss, "#EF4444", "#FFFFFF");
    drawPriceTag(activePos.entry_price, "#454753", "#FFFFFF");
  }} else if (TRADE && (cursor - 1) >= TRADE.entry_idx) {{
    drawPriceTag(TRADE.take_profit, "#16A34A", "#FFFFFF");
    drawPriceTag(TRADE.stop_loss, "#EF4444", "#FFFFFF");
    drawPriceTag(TRADE.entry_price, "#454753", "#FFFFFF");
  }}

  // Current live replay price tag on axis
  const lastClose = CANDLES[cursor - 1].c;
  drawPriceTag(lastClose, "#D8125B", "#FFFFFF");

  // Bottom Horizontal Date-Time Axis (X-axis)
  ctx.fillStyle = "#23252E";
  ctx.fillRect(0, plotH, W, bottomAxisH);
  ctx.strokeStyle = "#454753";
  ctx.beginPath(); ctx.moveTo(0, plotH); ctx.lineTo(W, plotH); ctx.stroke();
  ctx.font = "11px monospace";
  ctx.textAlign = "center";
  let lastLabelX = -1e9;
  let prevDay = null;
  for (let i = startIdx; i <= endIdx; i++) {{
    const x = idxToX(i);
    if (x < plotLeft + 38 || x > plotRight - 38) continue;
    const dKey = dayKey(CANDLES[i].ts, tzName);
    const isDayBoundary = prevDay !== null && dKey !== prevDay;
    if (x - lastLabelX >= 82 || (isDayBoundary && x - lastLabelX >= 52)) {{
      const lbl = formatAxisTs(CANDLES[i].ts, PAYLOAD.timeframe, tzName, isDayBoundary);
      ctx.fillStyle = isDayBoundary ? "#FFFFFF" : "#B8BAC6";
      ctx.font = isDayBoundary ? "bold 11px monospace" : "11px monospace";
      ctx.fillText(lbl, x, plotH + 17);
      lastLabelX = x;
      prevDay = dKey;
    }}
  }}

  // Highlight current replay candle timestamp on X-axis
  if (cursor >= 1 && cursor <= N) {{
    const rx = idxToX(cursor - 1);
    if (rx >= plotLeft + 20 && rx <= plotRight - 20) {{
      const rLbl = formatUtcTs(CANDLES[cursor - 1].ts, tzName).slice(5);
      const rw = Math.max(84, ctx.measureText(rLbl).width + 12);
      ctx.fillStyle = "#38BDF8";
      ctx.fillRect(rx - rw * 0.5, plotH + 2, rw, bottomAxisH - 4);
      ctx.fillStyle = "#1E2028";
      ctx.font = "bold 10px monospace";
      ctx.fillText(rLbl, rx, plotH + 17);
    }}
  }}

  // Crosshair & X/Y axis coordinate highlights
  if (hoverX !== null && hoverY !== null && hoverX >= plotLeft && hoverX <= plotRight && hoverY <= plotH) {{
    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(hoverX, 0); ctx.lineTo(hoverX, plotH); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(plotLeft, hoverY); ctx.lineTo(plotRight, hoverY); ctx.stroke();
    ctx.setLineDash([]);

    const hp = yToPrice(hoverY);
    drawPriceTag(hp, "#454753", "#FFFFFF");

    const hIdx = Math.floor(viewRight - (plotRight - hoverX) / barWidth);
    if (hIdx >= 0 && hIdx < cursor) {{
      const hc = CANDLES[hIdx];
      const hx = idxToX(hIdx);
      const tLbl = formatUtcTs(hc.ts, tzName).slice(5);
      const tw = Math.max(84, ctx.measureText(tLbl).width + 12);
      ctx.fillStyle = "#454753";
      ctx.fillRect(hx - tw * 0.5, plotH + 2, tw, bottomAxisH - 4);
      ctx.fillStyle = "#FFFFFF";
      ctx.font = "bold 10px monospace";
      ctx.textAlign = "center";
      ctx.fillText(tLbl, hx, plotH + 17);

      const clr = hc.c >= hc.o ? "#16A34A" : "#EF4444";
      let smaTxt = "";
      if (OPTS.sma) {{
        const s20 = hc.sma20 !== null ? hc.sma20.toFixed(DEC) : "--";
        const s80 = hc.sma80 !== null ? hc.sma80.toFixed(DEC) : "--";
        smaTxt = ` · <span style="color:#38BDF8;">SMA20:${{s20}}</span> <span style="color:#F59E0B;">SMA80:${{s80}}</span>`;
      }}
      const tzTag = tzName === "Asia/Kolkata" ? "IST" : "UTC";
      ohlcHud.innerHTML = `${{formatUtcTs(hc.ts, tzName)}} ${{tzTag}} · O:${{hc.o.toFixed(DEC)}} H:${{hc.h.toFixed(DEC)}} L:${{hc.l.toFixed(DEC)}} <span style="color:${{clr}};font-weight:700;">C:${{hc.c.toFixed(DEC)}}</span>${{smaTxt}}`;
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
