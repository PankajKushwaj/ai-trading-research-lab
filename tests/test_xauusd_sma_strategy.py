import pandas as pd
import pytest

from src.core.instrument_specs import InstrumentRegistry
from src.engine.backtest_engine import BacktestEngine
from src.engine.execution_engine import ExecutionConfig
from src.strategy.python_runner import (
    CausalBarContext,
    compile_and_run_python_strategy,
    validate_python_strategy_ast,
)
from src.strategy.xauusd_sma_strategy import (
    XAUUSD_SMA_20_80_CODE,
    build_xauusd_sma_20_80_spec,
)


def _make_df(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    ts = pd.date_range("2025-03-03 00:00", periods=len(rows), freq="30min", tz="UTC")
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


def test_xauusd_sma_strategy_passes_sandbox_validation():
    res = validate_python_strategy_ast(XAUUSD_SMA_20_80_CODE)
    assert res.valid, f"Sandbox validation failed: {res.errors}"
    assert res.has_on_bar is True
    assert res.has_compute_indicators is True
    assert res.errors == []


def test_long_entry_buy_stop_sizing_and_sma20_exit():
    # 80 doji bars trending up so SMA20 > SMA80 without triggering 2-candle setup during warmup
    rows = []
    for i in range(80):
        px = 2600.0 + i * 0.20
        rows.append((px, px + 0.30, px - 0.30, px))

    # Bar 80 (first bullish candle): o=2616.0, h=2617.0, l=2615.5, c=2616.8
    rows.append((2616.0, 2617.0, 2615.5, 2616.8))
    # Bar 81 (second bullish candle: HH, HL, HC): o=2616.8, h=2618.0, l=2616.2, c=2617.5
    # Buy Stop = 2617.5 + 0.20 = 2617.70; SL = 2615.5 - 0.10 = 2615.40
    # SL distance = 2.30 -> 1% of $10,000 ($100) / (2.30 * 100) = 0.43 lots
    rows.append((2616.8, 2618.0, 2616.2, 2617.5))
    # Bar 82: fills Buy Stop at 2617.70 (high=2618.5), low stays above SL (2616.5)
    rows.append((2617.4, 2618.5, 2616.5, 2618.0))
    # Bar 83: stays above SMA20
    rows.append((2618.0, 2619.0, 2617.5, 2618.2))
    # Bar 84: closes sharply below SMA20 (~2614.x) while staying above SL? Wait: SL is 2615.40,
    # so let's make SMA20 higher or test SMA20 exit cleanly with a wider SL:
    # Let's instead use Bar 80 low = 2610.0 so SL = 2609.90, and Bar 84 close = 2612.0 (< SMA20 ~2614)
    rows[80] = (2616.0, 2617.0, 2610.0, 2616.8)
    rows.append((2618.0, 2618.2, 2611.5, 2612.0))
    rows.append((2612.0, 2612.5, 2611.0, 2612.0))

    df = _make_df(rows)
    spec = build_xauusd_sma_20_80_spec()
    inst = InstrumentRegistry().get("XAUUSD")

    enriched, signals, long_exit, _ = compile_and_run_python_strategy(
        XAUUSD_SMA_20_80_CODE, df, spec, inst
    )
    assert len(signals) == 1
    sig = signals[0]
    assert sig["bar_index"] == 81
    assert sig["direction"] == "long"
    assert sig["order_type"] == "stop"
    assert sig["order_price"] == pytest.approx(2617.70)
    assert sig["stop_loss"] == pytest.approx(2609.90)
    assert sig["expiry_bars"] == 2
    # 1% of 10000 = 100; sl_dist = 2617.70 - 2609.90 = 7.80; lots = round(100 / 780, 2) = 0.13
    assert sig["lots"] == pytest.approx(0.13)
    assert bool(long_exit.iloc[84]) is True

    # Full BacktestEngine run
    res = BacktestEngine().run(
        df=df,
        strategy=spec,
        initial_balance=10_000.0,
        execution_config=ExecutionConfig(spread_pips=0.0, commission_per_lot=0.0, use_ltf_resolution=False),
    )
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.direction == "long"
    assert t.entry_price == pytest.approx(2617.70)
    assert t.stop_loss == pytest.approx(2609.90)
    assert t.exit_reason == "Exit Signal"
    assert t.exit_price == pytest.approx(2612.0)


def test_short_entry_sell_stop_and_sma20_exit():
    # 80 doji bars trending down so SMA20 < SMA80 without triggering 2-candle setup during warmup
    rows = []
    for i in range(80):
        px = 2700.0 - i * 0.20
        rows.append((px, px + 0.30, px - 0.30, px))

    # Bar 80 (first bearish candle): o=2684.0, h=2690.0, l=2683.0, c=2683.2
    rows.append((2684.0, 2690.0, 2683.0, 2683.2))
    # Bar 81 (second bearish candle: LH, LL, LC): o=2683.2, h=2684.0, l=2682.0, c=2682.5
    # Sell Stop = 2682.5 - 0.20 = 2682.30; SL = 2690.0 + 0.10 = 2690.10
    rows.append((2683.2, 2684.0, 2682.0, 2682.5))
    # Bar 82: fills Sell Stop at 2682.30 (low=2681.5), high stays below SL
    rows.append((2682.6, 2683.0, 2681.5, 2682.0))
    # Bar 83: closes above SMA20 (~2686.x) while staying below SL (2690.10)
    rows.append((2682.0, 2688.5, 2681.8, 2688.0))
    rows.append((2688.0, 2688.5, 2687.5, 2688.0))

    df = _make_df(rows)
    spec = build_xauusd_sma_20_80_spec()
    res = BacktestEngine().run(
        df=df,
        strategy=spec,
        initial_balance=10_000.0,
        execution_config=ExecutionConfig(spread_pips=0.0, commission_per_lot=0.0, use_ltf_resolution=False),
    )
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.direction == "short"
    assert t.entry_price == pytest.approx(2682.30)
    assert t.stop_loss == pytest.approx(2690.10)
    assert t.exit_reason == "Exit Signal"
    assert t.exit_price == pytest.approx(2688.0)


def test_pending_order_expires_after_two_complete_candles():
    rows = []
    for i in range(80):
        px = 2600.0 + i * 0.20
        rows.append((px, px + 0.30, px - 0.30, px))

    # Bar 80 & 81: Long setup -> Buy Stop = 2617.70
    rows.append((2616.0, 2617.0, 2615.5, 2616.8))
    rows.append((2616.8, 2618.0, 2616.2, 2617.5))
    # Bar 82 (candle 1): high=2617.60 < 2617.70 (not filled, also not bullish breakout)
    rows.append((2617.4, 2617.60, 2617.0, 2617.2))
    # Bar 83 (candle 2): high=2617.65 < 2617.70 (not filled -> expires after 2 complete candles)
    rows.append((2617.2, 2617.65, 2617.0, 2617.1))
    # Bar 84 (candle 3): high=2620.00 > 2617.70 (must NOT fill because order expired!)
    rows.append((2617.1, 2620.00, 2617.0, 2617.1))

    df = _make_df(rows)
    spec = build_xauusd_sma_20_80_spec()
    res = BacktestEngine().run(
        df=df,
        strategy=spec,
        initial_balance=10_000.0,
        execution_config=ExecutionConfig(spread_pips=0.0, commission_per_lot=0.0, use_ltf_resolution=False),
    )
    assert len(res.trades) == 0


def test_duplicate_on_bar_prevention_and_single_position_rule():
    rows = []
    for i in range(80):
        px = 2600.0 + i * 0.20
        rows.append((px, px + 0.30, px - 0.30, px))
    rows.append((2616.0, 2617.0, 2615.5, 2616.8))
    rows.append((2616.8, 2618.0, 2616.2, 2617.5))

    df = _make_df(rows)
    df["sma_20"] = df["close"].rolling(20).mean()
    df["sma_80"] = df["close"].rolling(80).mean()
    inst = InstrumentRegistry().get("XAUUSD")

    # Execute restricted code directly to test repeated on_bar calls on the same bar
    from RestrictedPython import compile_restricted
    from src.strategy.python_runner import _restricted_env

    env = _restricted_env()
    exec(compile_restricted(XAUUSD_SMA_20_80_CODE, "<test>", "exec"), env)
    on_bar = env["on_bar"]
    state = {}
    for idx in range(len(df)):
        ctx = CausalBarContext(df, idx, inst)
        on_bar(ctx, state)
        if idx == 81:
            assert ctx.pending_signal is not None
            # Call on_bar a second time for the exact same bar 81
            ctx_dup = CausalBarContext(df, idx, inst)
            on_bar(ctx_dup, state)
            assert ctx_dup.pending_signal is None


def test_same_candle_entry_and_sl_conservative():
    rows = []
    for i in range(80):
        px = 2600.0 + i * 0.20
        rows.append((px, px + 0.30, px - 0.30, px))

    # Bar 80 & 81: Long setup -> Buy Stop = 2617.70, SL = 2615.40
    rows.append((2616.0, 2617.0, 2615.5, 2616.8))
    rows.append((2616.8, 2618.0, 2616.2, 2617.5))
    # Bar 82: hits BOTH Buy Stop (high=2619.0 >= 2617.70) AND SL (low=2615.0 <= 2615.40)
    rows.append((2617.5, 2619.0, 2615.0, 2618.5))

    df = _make_df(rows)
    spec = build_xauusd_sma_20_80_spec()
    res = BacktestEngine().run(
        df=df,
        strategy=spec,
        initial_balance=10_000.0,
        execution_config=ExecutionConfig(spread_pips=0.0, commission_per_lot=0.0, use_ltf_resolution=False),
    )
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason == "Stop Loss"
    assert t.net_pnl_usd < 0
