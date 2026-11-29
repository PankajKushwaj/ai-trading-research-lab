import pandas as pd
import pytest

from src.analytics.analytics import compute_performance_analytics
from src.engine.execution_engine import ClosedTrade


def _trade(tid: str, pnl: float, risk: float, session: str, day: str) -> ClosedTrade:
    return ClosedTrade(
        trade_id=tid,
        symbol="XAUUSD",
        timeframe="h1",
        direction="long",
        entry_time_utc=f"{day}T08:00:00+00:00",
        entry_price=2600.0,
        exit_time_utc=f"{day}T10:00:00+00:00",
        exit_price=2610.0 if pnl > 0 else 2595.0,
        position_size_lots=0.1,
        stop_loss=2590.0,
        take_profit=2620.0,
        initial_risk_usd=risk,
        gross_pnl_usd=pnl + 1.0,
        net_pnl_usd=pnl,
        r_multiple=pnl / risk,
        trading_costs_usd=1.0,
        spread_cost_usd=0.4,
        commission_usd=0.6,
        slippage_cost_usd=0.0,
        entry_reason="test",
        exit_reason="TP" if pnl > 0 else "SL",
        resolution_method="single_bar",
        duration_bars=2,
        session_name=session,
    )


def test_analytics_metrics_match_manual_calculations():
    trades = [
        _trade("T1", +200.0, 100.0, "London", "2025-01-06"),
        _trade("T2", -100.0, 100.0, "London", "2025-01-07"),
        _trade("T3", -100.0, 100.0, "New York", "2025-01-08"),
        _trade("T4", +300.0, 100.0, "New York", "2025-01-09"),
    ]
    eq = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"], utc=True),
            "balance": [10200.0, 10100.0, 10000.0, 10300.0],
            "equity": [10200.0, 10100.0, 10000.0, 10300.0],
            "peak_equity": [10200.0, 10200.0, 10200.0, 10300.0],
            "drawdown_usd": [0.0, 100.0, 200.0, 0.0],
            "drawdown_pct": [0.0, 100.0 / 102.0, 200.0 / 102.0, 0.0],
        }
    )
    rep = compute_performance_analytics(trades, eq, initial_balance=10_000.0)
    # Gross profit = 500, gross loss = 200, net = +300, WR = 50%, PF = 2.5, Avg win=250, Avg loss=100, Avg RR = 2.5
    assert rep.total_trades == 4
    assert rep.win_rate_pct == pytest.approx(50.0)
    assert rep.gross_profit_usd == pytest.approx(500.0)
    assert rep.gross_loss_usd == pytest.approx(200.0)
    assert rep.net_profit_usd == pytest.approx(300.0)
    assert rep.profit_factor == pytest.approx(2.5)
    assert rep.average_rr == pytest.approx(2.5)
    assert rep.expectancy_usd == pytest.approx(75.0)
    assert rep.max_drawdown_usd == pytest.approx(200.0)
    assert rep.max_consecutive_losses == 2
    assert rep.recovery_factor == pytest.approx(1.5)
    assert len(rep.session_performance) == 2
