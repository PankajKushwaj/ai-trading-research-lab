import pandas as pd
import pytest

from src.core.database_manager import DatabaseManager
from src.core.risk_manager import RiskConfig
from src.engine.backtest_engine import BacktestEngine
from src.engine.execution_engine import ExecutionConfig
from src.strategy.indicators import compute_causal_swings_and_structure
from src.strategy.schema import ConditionGroup, ConditionRule, StrategySpec, TradeManagementSpec


def _make_bars(rows):
    ts = pd.date_range("2025-02-03 00:00:00", periods=len(rows), freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "volume": [100.0] * len(rows),
        }
    )


def test_manual_xauusd_trade_zero_lookahead_and_costs():
    # Bar 0 triggers condition (close > 2605).
    # Signal MUST NOT execute on bar 0; it executes at bar 1 open (2606.0) + spread (0.20 = 2 pips) = 2606.20!
    # SL = 2606.20 - 5.00 (50 pips) -> fixed_pips=50 -> SL computed at bar 0 close ref 2606.0 - 5.00 = 2601.00.
    # Let's use fixed_lots = 0.10, spread = 2.0 pips (0.20), comm = $6/lot ($0.60).
    # Bar 2 hits TP (bar 0 ref 2606.0 + 10.00 = 2616.00).
    # Actual profit = (2616.00 - 2606.20) * 100 * 0.10 - $0.60 = $98.00 - $0.60 = $97.40!
    df = _make_bars(
        [
            (2600.0, 2607.0, 2599.0, 2606.0),  # bar 0: close > 2605 triggers signal on bar 0 close
            (2606.0, 2609.0, 2604.0, 2608.0),  # bar 1: enters long at open_ask = 2606.20; stays above SL & below TP
            (2608.0, 2618.0, 2607.0, 2617.0),  # bar 2: hits TP = 2616.00
            (2617.0, 2618.0, 2615.0, 2616.0),  # bar 3
        ]
    )
    strat = StrategySpec(
        strategy_id="manual_long",
        name="Manual Long Test",
        symbol="XAUUSD",
        timeframe="h1",
        strategy_type="declarative",
        long_entry=ConditionGroup(logic="AND", rules=(ConditionRule("close", ">", 2605.0), ConditionRule("open", "<", 2601.0))),
        sl_mode="fixed_pips",
        sl_value=50.0,  # 5.00 price
        tp_mode="fixed_pips",
        tp_value=100.0,  # 10.00 price
        risk=RiskConfig(risk_mode="fixed_lots", risk_value=0.10, max_open_positions=1, max_trades_per_day=5),
    )
    exec_cfg = ExecutionConfig(spread_pips=2.0, commission_per_lot=6.0, slippage_pips=0.0, use_ltf_resolution=False)
    res = BacktestEngine().run(df=df, strategy=strat, initial_balance=10_000.0, execution_config=exec_cfg)

    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.entry_time_utc == pd.Timestamp("2025-02-03 01:00:00+00:00").isoformat()
    assert t.exit_time_utc == pd.Timestamp("2025-02-03 02:00:00+00:00").isoformat()
    assert t.entry_price == pytest.approx(2606.20)
    assert t.exit_price == pytest.approx(2616.00)
    assert t.position_size_lots == pytest.approx(0.10)
    assert t.commission_usd == pytest.approx(0.60)
    assert t.spread_cost_usd == pytest.approx(2.00)
    assert t.net_pnl_usd == pytest.approx(97.40)
    assert res.analytics.final_balance == pytest.approx(10_097.40)


def test_ambiguous_bar_conservative_vs_ltf_resolution():
    # Bar 0 triggers entry. Bar 1 enters at 1.1000.
    # Bar 2 touches BOTH SL (1.0950) and TP (1.1100).
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-02-03 00:00", periods=3, freq="1h", tz="UTC"),
            "open": [1.0990, 1.1000, 1.1010],
            "high": [1.1020, 1.1020, 1.1120],
            "low": [1.0980, 1.0990, 1.0940],
            "close": [1.1010, 1.1010, 1.1050],
            "volume": [100.0, 100.0, 100.0],
        }
    )
    strat = StrategySpec(
        strategy_id="ambig_test",
        name="Ambiguous Bar Test",
        symbol="EURUSD",
        timeframe="h1",
        strategy_type="declarative",
        long_entry=ConditionGroup(logic="AND", rules=(ConditionRule("open", "<", 1.0995),)),
        sl_mode="fixed_pips",
        sl_value=60.0,  # ref 1.1010 - 0.0060 = 1.0950
        tp_mode="fixed_pips",
        tp_value=90.0,  # ref 1.1010 + 0.0090 = 1.1100
        risk=RiskConfig(risk_mode="fixed_lots", risk_value=1.0),
    )

    # Without LTF -> conservative SL first
    res_cons = BacktestEngine().run(
        df=df,
        strategy=strat,
        execution_config=ExecutionConfig(spread_pips=0.0, commission_per_lot=0.0, use_ltf_resolution=False),
    )
    assert res_cons.trades[0].exit_reason == "Stop Loss"
    assert res_cons.trades[0].resolution_method == "ambiguous_conservative_sl_first"

    # With M1 LTF showing TP hit at 02:05 before SL at 02:15 -> resolves to Take Profit!
    ltf = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-02-03 02:05", "2025-02-03 02:15"], utc=True),
            "open": [1.1010, 1.1080],
            "high": [1.1110, 1.1080],
            "low": [1.1000, 1.0940],
            "close": [1.1100, 1.0950],
            "volume": [10.0, 10.0],
        }
    )
    res_ltf = BacktestEngine().run(
        df=df,
        strategy=strat,
        ltf_df=ltf,
        execution_config=ExecutionConfig(spread_pips=0.0, commission_per_lot=0.0, use_ltf_resolution=True, ltf_timeframe="m1"),
    )
    assert res_ltf.trades[0].exit_reason == "Take Profit"
    assert res_ltf.trades[0].resolution_method == "ltf_m1"


def test_partial_close_and_breakeven_management():
    # Entry at 2600.0, SL=2590.0 (1R=$10 move), TP=2630.0 (3R).
    # Partial close 50% at 1R (2610.0), move BE to entry (2600.0) at 1R.
    # Bar 2 hits 2612.0 (triggers partial 50% @ 2610.0 and BE -> 2600.0 for bar 3+).
    # Bar 3 drops to 2599.0 -> stopped at BE 2600.0 on remaining 50%!
    # Total P&L on 1.00 lot: 0.50*(2610-2600)*100 + 0.50*(2600-2600)*100 = +$500.00!
    df = _make_bars(
        [
            (2598.0, 2601.0, 2597.0, 2600.0),  # signal
            (2600.0, 2605.0, 2599.0, 2604.0),  # entry at 2600.0
            (2604.0, 2612.0, 2603.0, 2609.0),  # partial 50% @ 2610.0 (+500), BE -> 2600.0
            (2609.0, 2610.0, 2599.0, 2601.0),  # remaining 50% stopped at BE 2600.0
        ]
    )
    strat = StrategySpec(
        strategy_id="be_partial",
        name="BE + Partial Test",
        symbol="XAUUSD",
        timeframe="h1",
        strategy_type="declarative",
        long_entry=ConditionGroup(logic="AND", rules=(ConditionRule("open", "<", 2599.0),)),
        sl_mode="fixed_pips",
        sl_value=100.0,  # 10.00 -> SL = 2590.0
        tp_mode="rr_multiple",
        tp_value=3.0,    # 30.00 -> TP = 2630.0
        trade_management=TradeManagementSpec(breakeven_r=1.0, partial_close_r=1.0, partial_close_pct=0.5),
        risk=RiskConfig(risk_mode="fixed_lots", risk_value=1.0),
    )
    res = BacktestEngine().run(
        df=df,
        strategy=strat,
        initial_balance=10_000.0,
        execution_config=ExecutionConfig(spread_pips=0.0, commission_per_lot=0.0, use_ltf_resolution=False),
    )
    assert len(res.trades) == 1
    assert res.trades[0].net_pnl_usd == pytest.approx(500.0)
    assert res.analytics.final_balance == pytest.approx(10_500.0)
    assert "partial" in res.trades[0].exit_reason.lower()


def test_causal_swings_do_not_repaint_with_future_bars():
    rows = [
        (100, 101, 99, 100),
        (100, 102, 99, 101),
        (101, 105, 100, 104),  # candidate pivot high at idx=2
        (104, 104, 101, 102),
        (102, 103, 100, 101),
        (101, 102, 99, 100),   # idx=5 confirms pivot at idx=2 (right=3)
        (100, 101, 98, 99),
    ]
    df_short = _make_bars(rows[:5])
    df_full = _make_bars(rows)
    s_short = compute_causal_swings_and_structure(df_short, left=2, right=3)
    s_full = compute_causal_swings_and_structure(df_full, left=2, right=3)
    # Prefix rows [0..4] must be bit-for-bit identical regardless of future rows [5..6]
    pd.testing.assert_frame_equal(s_short, s_full.iloc[:5])


def test_backtest_database_persistence(tmp_path):
    df = _make_bars(
        [
            (2600.0, 2607.0, 2599.0, 2606.0),
            (2606.0, 2609.0, 2604.0, 2608.0),
            (2608.0, 2618.0, 2607.0, 2617.0),
        ]
    )
    strat = StrategySpec(
        strategy_id="persist_test",
        name="Persist Test",
        symbol="XAUUSD",
        timeframe="h1",
        strategy_type="declarative",
        long_entry=ConditionGroup(logic="AND", rules=(ConditionRule("open", "<", 2601.0),)),
        sl_mode="fixed_pips",
        sl_value=50.0,
        tp_mode="fixed_pips",
        tp_value=100.0,
        risk=RiskConfig(risk_mode="fixed_lots", risk_value=0.10),
    )
    res = BacktestEngine().run(
        df=df,
        strategy=strat,
        execution_config=ExecutionConfig(spread_pips=1.0, commission_per_lot=6.0, use_ltf_resolution=False),
    )
    db = DatabaseManager(db_path=tmp_path / "bt.db")
    db.save_backtest_result(res)
    runs = db.list_backtests()
    assert len(runs) == 1
    trades = db.get_backtest_trades(res.backtest_id)
    assert len(trades) == 1
    assert trades[0]["net_pnl_usd"] == pytest.approx(res.trades[0].net_pnl_usd)
