from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.database_manager import DatabaseManager
from src.core.instrument_specs import InstrumentRegistry
from src.core.position_tool import (
    PositionDrawing,
    compute_position_metrics,
    convert_drawing_to_backtest_result,
)


def test_long_and_short_position_calculations_across_instruments():
    reg = InstrumentRegistry()

    # XAUUSD Long: contract_size=100, point_size=0.001, pip_size=0.01
    xau_spec = reg.get("XAUUSD")
    long_pos = PositionDrawing(
        drawing_id="pos_xau_long",
        symbol="XAUUSD",
        direction="long",
        entry_ts=1710504000,
        end_ts=1710540000,
        entry_price=2650.0,
        stop_loss=2640.0,
        take_profit=2675.0,
        account_balance=10000.0,
        risk_pct=1.0,
    )
    m_long = compute_position_metrics(long_pos, xau_spec, current_price=2660.0)
    assert m_long["is_valid"] is True
    assert m_long["contract_size"] == 100.0
    assert m_long["rr_ratio"] == pytest.approx(2.5)
    assert m_long["sl_points"] == pytest.approx(1000.0)
    assert m_long["tp_points"] == pytest.approx(2500.0)
    assert m_long["sl_pct"] == pytest.approx((10.0 / 2650.0) * 100.0, rel=1e-3)
    assert m_long["tp_pct"] == pytest.approx((25.0 / 2650.0) * 100.0, rel=1e-3)
    assert m_long["lots"] == pytest.approx(0.10)
    assert m_long["risk_amount"] == pytest.approx(100.0)
    assert m_long["reward_amount"] == pytest.approx(250.0)
    assert m_long["open_pnl"] == pytest.approx(100.0)

    # EURUSD Short: contract_size=100000, point_size=0.00001, pip_size=0.0001
    eur_spec = reg.get("EURUSD")
    short_pos = PositionDrawing(
        drawing_id="pos_eur_short",
        symbol="EURUSD",
        direction="short",
        entry_ts=1710504000,
        end_ts=1710540000,
        entry_price=1.1000,
        stop_loss=1.1020,
        take_profit=1.0940,
        account_balance=10000.0,
        risk_pct=1.0,
    )
    m_short = compute_position_metrics(short_pos, eur_spec, current_price=1.0980)
    assert m_short["is_valid"] is True
    assert m_short["contract_size"] == 100000.0
    assert m_short["rr_ratio"] == pytest.approx(3.0)
    assert m_short["lots"] == pytest.approx(0.50)
    assert m_short["risk_amount"] == pytest.approx(100.0)
    assert m_short["reward_amount"] == pytest.approx(300.0)
    assert m_short["open_pnl"] == pytest.approx(100.0)


def test_invalid_or_zero_sl_tp_rejected_cleanly():
    reg = InstrumentRegistry()
    spec = reg.get("XAUUSD")

    bad_long = PositionDrawing(
        drawing_id="bad_1",
        symbol="XAUUSD",
        direction="long",
        entry_ts=1710504000,
        end_ts=1710510000,
        entry_price=2650.0,
        stop_loss=2655.0,  # invalid: SL above entry for long
        take_profit=2670.0,
    )
    res1 = compute_position_metrics(bad_long, spec)
    assert res1["is_valid"] is False
    assert "LONG" in res1["validation_error"]

    zero_sl = PositionDrawing(
        drawing_id="bad_2",
        symbol="XAUUSD",
        direction="short",
        entry_ts=1710504000,
        end_ts=1710510000,
        entry_price=2650.0,
        stop_loss=0.0,
        take_profit=2630.0,
    )
    res2 = compute_position_metrics(zero_sl, spec)
    assert res2["is_valid"] is False


def test_drawing_persistence_and_backtest_conversion(tmp_path: Path):
    db = DatabaseManager(db_path=tmp_path / "draw_test.db")
    reg = InstrumentRegistry()
    spec = reg.get("XAUUSD")

    ts = pd.date_range("2024-03-15 00:00:00", periods=40, freq="1h", tz="UTC")
    closes = np.linspace(2645.0, 2680.0, 40)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": closes - 1.0,
            "high": closes + 2.0,
            "low": closes - 2.0,
            "close": closes,
            "volume": np.full(40, 150.0),
        }
    )

    drawing = PositionDrawing(
        drawing_id="pos_persist_1",
        symbol="XAUUSD",
        direction="long",
        entry_ts=int(ts[10].timestamp()),
        end_ts=int(ts[25].timestamp()),
        entry_price=float(closes[10]),
        stop_loss=float(closes[10] - 8.0),
        take_profit=float(closes[10] + 16.0),
        account_balance=10000.0,
        risk_pct=1.0,
    )
    db.save_position_drawing(drawing.to_dict())
    loaded = db.list_position_drawings("XAUUSD")
    assert len(loaded) == 1
    assert loaded[0]["entry_ts"] == drawing.entry_ts

    bt_res = convert_drawing_to_backtest_result(drawing, df, spec, timeframe="h1")
    db.save_backtest_result(bt_res)
    assert len(bt_res.trades) == 1
    assert bt_res.trades[0].exit_reason == "take_profit"
    assert bt_res.trades[0].net_pnl_usd > 0
    assert len(db.list_backtests()) == 1

    db.delete_position_drawing("pos_persist_1")
    assert db.list_position_drawings("XAUUSD") == []


def test_usdjpy_conversion_qty_override_and_canvas_tools():
    from unittest.mock import patch
    from src.ui.components.tv_chart_replay import render_tv_chart_replay, resolve_replay_index_for_timestamp

    reg = InstrumentRegistry()
    jpy_spec = reg.get("USDJPY")
    pos = PositionDrawing(
        drawing_id="pos_jpy",
        symbol="USDJPY",
        direction="short",
        entry_ts=1710504000,
        end_ts=1710540000,
        entry_price=150.000,
        stop_loss=150.500,
        take_profit=149.000,
        account_balance=10000.0,
        risk_pct=1.0,
        quantity_override_lots=0.40,
    )
    m = compute_position_metrics(pos, jpy_spec, current_price=149.500)
    assert m["is_valid"] is True
    assert m["lots"] == pytest.approx(0.40)
    assert m["rr_ratio"] == pytest.approx(2.0)
    assert m["open_pnl"] > 0

    # Cross-timeframe anchoring for drawing entry_ts & end_ts (D1 vs H1)
    h1_ts = [1710460800 + i * 3600 for i in range(48)]
    d1_ts = [1710460800, 1710547200]
    assert h1_ts[resolve_replay_index_for_timestamp(h1_ts, pos.entry_ts)] == pos.entry_ts
    assert d1_ts[resolve_replay_index_for_timestamp(d1_ts, pos.entry_ts)] == 1710460800

    # Rendered chart includes Long/Short tools, lock/dup/reset/del, and instrument spec
    ts = pd.date_range("2024-03-15 00:00:00", periods=30, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": np.full(30, 150.0),
            "high": np.full(30, 150.5),
            "low": np.full(30, 149.5),
            "close": np.full(30, 150.1),
            "volume": np.full(30, 100.0),
        }
    )
    with patch("src.ui.components.tv_chart_replay.st.iframe") as mock_iframe:
        render_tv_chart_replay(
            df_candles=df,
            symbol="USDJPY",
            timeframe="h1",
            price_decimals=jpy_spec.price_decimals,
            drawings=[pos.to_dict()],
            instrument_spec=jpy_spec.to_dict(),
        )
    html = mock_iframe.call_args.args[0]
    for token in ("btnLongTool", "btnShortTool", "btnLockPos", "btnDupPos", "btnResetPos", "btnDelPos", "hitTestPos", "computeJsPosMetrics"):
        assert token in html
