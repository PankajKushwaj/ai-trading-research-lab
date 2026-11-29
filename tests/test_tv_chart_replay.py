from __future__ import annotations

import hashlib
import hmac
import os
import secrets as _secrets
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.ui.components.tv_chart_replay import (
    compute_nice_price_step,
    format_axis_timestamp,
    prepare_tv_replay_payload,
    render_tv_chart_replay,
    resolve_replay_index_for_timestamp,
)


def _authenticated_session() -> dict:
    """Return a pre-authenticated session_state dict for AppTest."""
    secret = "a" * 64
    token = _secrets.token_hex(32)
    sig = hmac.new(secret.encode(), token.encode(), hashlib.sha256).hexdigest()
    return {
        "_auth_ok": True,
        "_auth_token": token,
        "_auth_token_sig": sig,
        "_auth_last_active": time.time(),
    }


_ENV_PATCH = {
    "APP_USER_ID": "Pankaj Kushwah",
    "SESSION_SECRET": "a" * 64,
    "SESSION_TIMEOUT_SECS": "86400",
}


def _sample_candles(n: int = 80) -> pd.DataFrame:
    ts = pd.date_range("2024-01-02 00:00:00", periods=n, freq="1h", tz="UTC")
    base = 2040.0 + np.cumsum(np.sin(np.arange(n) * 0.25) * 1.4)
    opens = base
    closes = base + np.cos(np.arange(n) * 0.4) * 0.9
    highs = np.maximum(opens, closes) + 1.2
    lows = np.minimum(opens, closes) - 1.1
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.linspace(100, 500, n),
        }
    )


def test_prepare_tv_replay_payload_with_trade_and_no_trade():
    df = _sample_candles(60)
    trade = {
        "direction": "long",
        "entry_time_utc": df.loc[25, "timestamp"].isoformat(),
        "exit_time_utc": df.loc[42, "timestamp"].isoformat(),
        "entry_price": float(df.loc[25, "close"]),
        "exit_price": float(df.loc[42, "close"]),
        "stop_loss": float(df.loc[25, "close"] - 4.0),
        "take_profit": float(df.loc[25, "close"] + 8.0),
        "net_pnl_usd": 320.5,
        "r_multiple": 1.6,
        "position_size_lots": 0.2,
    }

    payload = prepare_tv_replay_payload(df, trade=trade, price_decimals=3)
    assert len(payload["candles"]) == 60
    assert payload["decimals"] == 3
    assert payload["trade"] is not None
    assert payload["trade"]["entry_idx"] == 25
    assert payload["trade"]["exit_idx"] == 42
    assert payload["trade"]["direction"] == "long"
    assert "pdh" in payload["candles"][0]
    assert "bos_b" in payload["candles"][0]

    free_payload = prepare_tv_replay_payload(df, trade=None, price_decimals=5)
    assert len(free_payload["candles"]) == 60
    assert free_payload["trade"] is None
    assert free_payload["decimals"] == 5


def test_prepare_tv_replay_payload_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        prepare_tv_replay_payload(pd.DataFrame())


def test_prepare_tv_replay_payload_computes_causal_sma20_and_sma80_with_warmup():
    df = _sample_candles(140)
    # 80 warmup bars + 60 displayed bars
    payload = prepare_tv_replay_payload(df, trade=None, price_decimals=3, warmup_bars=80)
    assert len(payload["candles"]) == 60
    # First displayed bar is bar 80 of df: both SMA 20 and SMA 80 are valid immediately
    first_bar = payload["candles"][0]
    expected_sma20 = float(df["close"].iloc[61:81].mean())
    expected_sma80 = float(df["close"].iloc[1:81].mean())
    assert first_bar["sma20"] == pytest.approx(expected_sma20, rel=1e-9)
    assert first_bar["sma80"] == pytest.approx(expected_sma80, rel=1e-9)


def test_render_tv_chart_replay_invokes_html_component():
    df = _sample_candles(100)
    with patch("src.ui.components.tv_chart_replay.st.iframe") as mock_iframe:
        enriched = render_tv_chart_replay(
            df_candles=df,
            symbol="XAUUSD",
            timeframe="h1",
            trade=None,
            price_decimals=3,
            show_sma=True,
            height=620,
        )
    assert len(enriched) == 100
    assert "pdh" in enriched.columns
    assert "sma_20" in enriched.columns
    assert "sma_80" in enriched.columns
    mock_iframe.assert_called_once()
    rendered_html = mock_iframe.call_args.args[0]
    assert "btnCut" in rendered_html
    assert "btnPlay" in rendered_html
    assert "tvCanvas" in rendered_html
    assert "findIndexAtOrBeforeTs" in rendered_html
    assert "shouldResumePlay" in rendered_html
    assert "#38BDF8" in rendered_html
    assert "SMA20" in rendered_html
    assert "SMA80" in rendered_html
    assert "XAUUSD" in rendered_html


def test_cross_timeframe_timestamp_anchor_and_weekend_gaps():
    # Build realistic Friday -> Monday (weekend gap) H1, H4, and D1 candles
    h1_ts = pd.concat(
        [
            pd.Series(pd.date_range("2024-03-15 00:00:00", periods=22, freq="1h", tz="UTC")),  # Friday
            pd.Series(pd.date_range("2024-03-18 00:00:00", periods=24, freq="1h", tz="UTC")),  # Monday
        ],
        ignore_index=True,
    )
    h4_ts = pd.concat(
        [
            pd.Series(pd.date_range("2024-03-15 00:00:00", periods=6, freq="4h", tz="UTC")),
            pd.Series(pd.date_range("2024-03-18 00:00:00", periods=6, freq="4h", tz="UTC")),
        ],
        ignore_index=True,
    )
    d1_ts = pd.to_datetime(["2024-03-14 00:00:00", "2024-03-15 00:00:00", "2024-03-18 00:00:00"], utc=True)

    def _mk_df(ts_seq):
        n = len(ts_seq)
        return pd.DataFrame(
            {
                "timestamp": ts_seq,
                "open": np.full(n, 2150.0),
                "high": np.full(n, 2155.0),
                "low": np.full(n, 2145.0),
                "close": np.full(n, 2152.0),
                "volume": np.full(n, 100.0),
            }
        )

    p_h1 = prepare_tv_replay_payload(_mk_df(h1_ts), price_decimals=2)
    p_h4 = prepare_tv_replay_payload(_mk_df(h4_ts), price_decimals=2)
    p_d1 = prepare_tv_replay_payload(_mk_df(d1_ts), price_decimals=2)

    ts_h1 = [c["ts"] for c in p_h1["candles"]]
    ts_h4 = [c["ts"] for c in p_h4["candles"]]
    ts_d1 = [c["ts"] for c in p_d1["candles"]]

    # 1H -> 1D -> 1H anchored at Friday 14:00 UTC
    anchor_fri_14 = int(pd.Timestamp("2024-03-15 14:00:00", tz="UTC").timestamp())
    idx_d1 = resolve_replay_index_for_timestamp(ts_d1, anchor_fri_14)
    assert p_d1["candles"][idx_d1]["t"] == "2024-03-15 00:00"
    idx_h1_back = resolve_replay_index_for_timestamp(ts_h1, anchor_fri_14)
    assert p_h1["candles"][idx_h1_back]["t"] == "2024-03-15 14:00"

    # 1D -> 4H -> 1H anchored at Friday 14:00 UTC maps to 12:00 H4 (<= 14:00) and back to 14:00 H1
    idx_h4 = resolve_replay_index_for_timestamp(ts_h4, anchor_fri_14)
    assert p_h4["candles"][idx_h4]["t"] == "2024-03-15 12:00"
    assert p_h4["candles"][idx_h4]["ts"] <= anchor_fri_14

    # Weekend gap: Saturday 12:00 UTC must map to Friday's last candle, NEVER Monday's future candle
    weekend_ts = int(pd.Timestamp("2024-03-16 12:00:00", tz="UTC").timestamp())
    assert p_h1["candles"][resolve_replay_index_for_timestamp(ts_h1, weekend_ts)]["t"] == "2024-03-15 21:00"
    assert p_d1["candles"][resolve_replay_index_for_timestamp(ts_d1, weekend_ts)]["t"] == "2024-03-15 00:00"


def test_chart_replay_page_both_modes_in_streamlit():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    with patch.dict(os.environ, _ENV_PATCH, clear=False):
        at = AppTest.from_file(app_path, default_timeout=25)
        auth = _authenticated_session()
        for k, v in auth.items():
            at.session_state[k] = v
        at.run()
        at.sidebar.radio[0].set_value("Chart Replay").run()
    assert len(at.exception) == 0
    assert at.title[0].value == "Chart Replay"

    # Switch to Free Market Chart Replay mode inside Chart Replay page
    mode_radios = [r for r in at.radio if r.label == "Replay Mode"]
    assert len(mode_radios) == 1
    with patch.dict(os.environ, _ENV_PATCH, clear=False):
        mode_radios[0].set_value("Free Market Chart Replay").run()
    assert len(at.exception) == 0


def test_dual_axis_nice_steps_timeframes_and_timezones():
    # XAUUSD vs EURUSD vs USDJPY nice price steps
    assert compute_nice_price_step(42.0, target_ticks=6) in (5.0, 10.0)
    assert compute_nice_price_step(0.012, target_ticks=6) == pytest.approx(0.002)
    assert compute_nice_price_step(1.2, target_ticks=6) == pytest.approx(0.2)

    # 2024-03-15 10:00:00 UTC -> 15:30 IST
    ts = int(pd.Timestamp("2024-03-15 10:00:00", tz="UTC").timestamp())
    for tf in ("M1", "M5", "M15", "M30", "H1", "H4"):
        assert format_axis_timestamp(ts, tf, "UTC", is_day_boundary=False) == "10:00"
        assert format_axis_timestamp(ts, tf, "Asia/Kolkata", is_day_boundary=False) == "15:30"
        assert format_axis_timestamp(ts, tf, "UTC", is_day_boundary=True) == "15 Mar"
    assert format_axis_timestamp(ts, "D1", "UTC") == "15 Mar"
    assert format_axis_timestamp(ts, "W1", "UTC") == "15 Mar 2024"
    assert format_axis_timestamp(ts, "MN1", "UTC") == "Mar 2024"


def test_dual_axis_controls_and_large_dataset_render():
    df = _sample_candles(2500)
    with patch("src.ui.components.tv_chart_replay.st.iframe") as mock_iframe:
        enriched = render_tv_chart_replay(
            df_candles=df,
            symbol="EURUSD",
            timeframe="m15",
            price_decimals=5,
        )
    assert len(enriched) == 2500
    html = mock_iframe.call_args.args[0]
    for token in (
        "tzSel",
        "btnXAuto",
        "btnResetX",
        "btnYAuto",
        "btnResetY",
        "btnYZoomIn",
        "btnYZoomOut",
        "btnLockY",
        "btnFlipY",
        "btnResetBoth",
        "btnFitAll",
        "yMinInput",
        "yMaxInput",
        "nicePriceStep",
        "formatAxisTs",
        "drawPriceTag",
    ):
        assert token in html


def test_left_drawing_tools_toolbar_has_exact_two_groups_and_tools():
    df = _sample_candles(60)
    with patch("src.ui.components.tv_chart_replay.st.iframe") as mock_iframe:
        render_tv_chart_replay(
            df_candles=df,
            symbol="XAUUSD",
            timeframe="h1",
            price_decimals=2,
        )
    html = mock_iframe.call_args.args[0]

    # Exact two groups + cursor + style + undo/redo/dup/del
    for required in (
        "leftDrawBar",
        "btnCursorTool",
        "grpTrendBtn",
        "grpShapeBtn",
        "Trend Line Tools",
        "Shape Tools",
        "trend_line",
        "horizontal_line",
        "vertical_line",
        "ray",
        "extended_line",
        "horizontal_ray",
        "rectangle",
        "ellipse",
        "triangle",
        "polyline",
        "brush",
        "drawColorInput",
        "drawWidthSel",
        "drawStyleSel",
        "btnDrawUndo",
        "btnDrawRedo",
        "btnDrawDup",
        "btnDrawDel",
        "screenToPt",
        "ptToScreen",
    ):
        assert required in html

    # Strictly no forbidden categories
    for forbidden in ("Fibonacci", "fibonacci", "Annotation", "Measurement", "Channel"):
        assert forbidden not in html
