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

from src.ui.components.tv_chart_replay import prepare_tv_replay_payload, render_tv_chart_replay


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
    assert "SMA20" in rendered_html
    assert "SMA80" in rendered_html
    assert "XAUUSD" in rendered_html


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
