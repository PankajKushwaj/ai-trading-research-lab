import pandas as pd
import pytest

from src.analytics.chart_visualizer import (
    build_candlestick_replay_figure,
    build_distribution_figures,
    build_monthly_heatmap,
)
from src.analytics.correlation_engine import (
    analyze_portfolio_usd_exposure,
    compute_returns_correlation,
    compute_rolling_correlations,
)
from src.core.instrument_specs import InstrumentRegistry
from src.data.data_manager import DataManager
from src.engine.portfolio_manager import MultiInstrumentPortfolioRunner
from src.strategy.strategy_engine import get_builtin_presets


def test_candlestick_replay_and_analytics_charts():
    ts = pd.date_range("2025-04-01 00:00", periods=40, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [2600.0 + i * 0.5 for i in range(40)],
            "high": [2603.0 + i * 0.5 for i in range(40)],
            "low": [2598.0 + i * 0.5 for i in range(40)],
            "close": [2601.0 + i * 0.5 for i in range(40)],
            "volume": [100.0] * 40,
        }
    )
    trade = {
        "direction": "long",
        "entry_time_utc": ts[10].isoformat(),
        "entry_price": 2605.0,
        "exit_time_utc": ts[25].isoformat(),
        "exit_price": 2615.0,
        "stop_loss": 2600.0,
        "take_profit": 2615.0,
        "net_pnl_usd": 100.0,
    }
    fig, view = build_candlestick_replay_figure(df, trade=trade, replay_end_idx=15)
    assert len(view) == 15
    assert len(fig.data) >= 1

    trades_df = pd.DataFrame(
        [
            {"exit_time_utc": "2025-04-02T10:00:00+00:00", "net_pnl_usd": 150.0, "r_multiple": 1.5, "duration_bars": 5},
            {"exit_time_utc": "2025-05-03T12:00:00+00:00", "net_pnl_usd": -100.0, "r_multiple": -1.0, "duration_bars": 3},
        ]
    )
    assert len(build_monthly_heatmap(trades_df).data) == 1
    f_pnl, f_r, f_dur = build_distribution_figures(trades_df)
    assert len(f_pnl.data) == 2
    assert len(f_r.data) == 1
    assert len(f_dur.data) == 1


def test_real_correlation_rolling_and_usd_exposure():
    mgr = DataManager()
    reg = InstrumentRegistry()
    rep = compute_returns_correlation(
        data_mgr=mgr,
        symbols=["XAUUSD", "EURUSD", "GBPUSD", "USDJPY"],
        timeframe="d1",
        start_utc="2023-01-01",
        end_utc="2026-10-18",
    )
    assert rep.sample_days > 500
    assert rep.correlation_matrix.shape == (4, 4)

    rolling = compute_rolling_correlations(rep.returns_df, "XAUUSD", "EURUSD", windows=(20, 50, 100))
    assert list(rolling.columns) == ["corr_20d", "corr_50d", "corr_100d"]
    assert rolling["corr_20d"].dropna().between(-1.0, 1.0).all()

    # Long EURUSD (1 lot @ 1.10 -> -$110,000 USD) + Long XAUUSD (1 lot @ 2650 -> -$265,000 USD) -> NET SHORT USD
    exp = analyze_portfolio_usd_exposure(
        positions=[
            {"symbol": "EURUSD", "direction": "long", "lots": 1.0, "price": 1.10},
            {"symbol": "XAUUSD", "direction": "long", "lots": 1.0, "price": 2650.0},
        ],
        registry=reg,
        corr_matrix=pd.DataFrame([[1.0, 0.85], [0.85, 1.0]], index=["EURUSD", "XAUUSD"], columns=["EURUSD", "XAUUSD"]),
    )
    assert exp.net_usd_exposure_usd == pytest.approx(-375_000.0)
    assert exp.net_usd_direction == "NET SHORT USD"
    assert len(exp.correlated_warnings) == 1


def test_multi_instrument_portfolio_runner():
    runner = MultiInstrumentPortfolioRunner()
    strat = get_builtin_presets("XAUUSD", "h1")["EMA 20/50 Crossover + ATR Risk"]
    p_res = runner.run_portfolio(
        base_strategy=strat,
        symbols=["XAUUSD", "EURUSD"],
        timeframe="h1",
        start_utc="2025-01-01",
        end_utc="2026-10-18",
        initial_balance=10_000.0,
    )
    assert set(p_res.per_instrument.keys()) == {"XAUUSD", "EURUSD"}
    assert p_res.combined_analytics.total_trades == (
        p_res.per_instrument["XAUUSD"].analytics.total_trades
        + p_res.per_instrument["EURUSD"].analytics.total_trades
    )
    assert not p_res.combined_equity_curve.empty
