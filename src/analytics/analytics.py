from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.engine.execution_engine import ClosedTrade


@dataclass
class AnalyticsReport:
    """Comprehensive backtest performance report (zero fabricated metrics)."""

    total_trades: int
    winning_trades: int
    losing_trades: int
    breakeven_trades: int
    win_rate_pct: float
    initial_balance: float
    final_balance: float
    net_profit_usd: float
    net_return_pct: float
    gross_profit_usd: float
    gross_loss_usd: float
    total_trading_costs_usd: float
    profit_factor: float | None
    average_win_usd: float
    average_loss_usd: float
    average_rr: float | None
    average_r_multiple: float | None
    expectancy_usd: float
    expectancy_r: float | None
    max_drawdown_usd: float
    max_drawdown_pct: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    sharpe_ratio: float | None
    sortino_ratio: float | None
    recovery_factor: float | None
    cagr_pct: float | None
    monthly_performance: list[dict[str, Any]]
    yearly_performance: list[dict[str, Any]]
    session_performance: list[dict[str, Any]]
    long_vs_short: list[dict[str, Any]]
    instrument_performance: list[dict[str, Any]]

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in (
            "monthly_performance",
            "yearly_performance",
            "session_performance",
            "long_vs_short",
            "instrument_performance",
        ):
            d.pop(k, None)
        return d


def _max_streaks(pnls: list[float]) -> tuple[int, int]:
    max_w = max_l = cur_w = cur_l = 0
    for p in pnls:
        if p > 0:
            cur_w += 1
            cur_l = 0
            max_w = max(max_w, cur_w)
        elif p < 0:
            cur_l += 1
            cur_w = 0
            max_l = max(max_l, cur_l)
        else:
            cur_w = 0
            cur_l = 0
    return max_w, max_l


def _group_breakdown(df_trades: pd.DataFrame, group_col: str) -> list[dict[str, Any]]:
    if df_trades.empty or group_col not in df_trades.columns:
        return []
    rows: list[dict[str, Any]] = []
    for key, grp in df_trades.groupby(group_col, sort=True):
        wins = int((grp["net_pnl_usd"] > 0).sum())
        total = int(len(grp))
        gp = float(grp.loc[grp["net_pnl_usd"] > 0, "net_pnl_usd"].sum())
        gl = float(-grp.loc[grp["net_pnl_usd"] < 0, "net_pnl_usd"].sum())
        pf = (gp / gl) if gl > 0 else None
        rows.append(
            {
                group_col: str(key),
                "trades": total,
                "wins": wins,
                "win_rate_pct": round((wins / total) * 100.0, 2) if total else 0.0,
                "net_pnl_usd": round(float(grp["net_pnl_usd"].sum()), 2),
                "profit_factor": round(pf, 3) if pf is not None else None,
                "avg_r": round(float(grp["r_multiple"].dropna().mean()), 3)
                if grp["r_multiple"].notna().any()
                else None,
            }
        )
    return rows


def compute_performance_analytics(
    trades: list[ClosedTrade],
    equity_curve: pd.DataFrame,
    initial_balance: float,
) -> AnalyticsReport:
    """Compute exact financial performance statistics from closed trades and equity curve."""
    if not trades:
        max_dd_usd = float(equity_curve["drawdown_usd"].max()) if not equity_curve.empty else 0.0
        max_dd_pct = float(equity_curve["drawdown_pct"].max()) if not equity_curve.empty else 0.0
        return AnalyticsReport(
            total_trades=0,
            winning_trades=0,
            losing_trades=0,
            breakeven_trades=0,
            win_rate_pct=0.0,
            initial_balance=round(initial_balance, 2),
            final_balance=round(initial_balance, 2),
            net_profit_usd=0.0,
            net_return_pct=0.0,
            gross_profit_usd=0.0,
            gross_loss_usd=0.0,
            total_trading_costs_usd=0.0,
            profit_factor=None,
            average_win_usd=0.0,
            average_loss_usd=0.0,
            average_rr=None,
            average_r_multiple=None,
            expectancy_usd=0.0,
            expectancy_r=None,
            max_drawdown_usd=round(max_dd_usd, 2),
            max_drawdown_pct=round(max_dd_pct, 2),
            max_consecutive_wins=0,
            max_consecutive_losses=0,
            sharpe_ratio=None,
            sortino_ratio=None,
            recovery_factor=None,
            cagr_pct=0.0,
            monthly_performance=[],
            yearly_performance=[],
            session_performance=[],
            long_vs_short=[],
            instrument_performance=[],
        )

    df_t = pd.DataFrame([t.__dict__ for t in trades])
    pnls = df_t["net_pnl_usd"].astype(float).tolist()
    wins_mask = df_t["net_pnl_usd"] > 0
    loss_mask = df_t["net_pnl_usd"] < 0
    be_mask = df_t["net_pnl_usd"] == 0

    total = len(df_t)
    win_cnt = int(wins_mask.sum())
    loss_cnt = int(loss_mask.sum())
    be_cnt = int(be_mask.sum())
    win_rate = (win_cnt / total) * 100.0

    gross_profit = float(df_t.loc[wins_mask, "net_pnl_usd"].sum())
    gross_loss = float(-df_t.loc[loss_mask, "net_pnl_usd"].sum())
    net_profit = float(df_t["net_pnl_usd"].sum())
    total_costs = float(df_t["trading_costs_usd"].sum())
    final_bal = initial_balance + net_profit
    net_ret_pct = (net_profit / initial_balance) * 100.0 if initial_balance > 0 else 0.0

    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else None
    avg_win = (gross_profit / win_cnt) if win_cnt > 0 else 0.0
    avg_loss = (gross_loss / loss_cnt) if loss_cnt > 0 else 0.0
    avg_rr = (avg_win / avg_loss) if avg_loss > 0 else None

    r_series = df_t["r_multiple"].dropna().astype(float)
    avg_r = float(r_series.mean()) if not r_series.empty else None
    expectancy_usd = net_profit / total
    expectancy_r = avg_r

    max_w_streak, max_l_streak = _max_streaks(pnls)

    if not equity_curve.empty:
        max_dd_usd = float(equity_curve["drawdown_usd"].max())
        max_dd_pct = float(equity_curve["drawdown_pct"].max())
        eq_tmp = equity_curve[["timestamp", "equity"]].copy()
        eq_tmp["day"] = pd.to_datetime(eq_tmp["timestamp"], utc=True).dt.date
        daily_eq = eq_tmp.groupby("day")["equity"].last()
        daily_ret = daily_eq.pct_change().dropna()
        if len(daily_ret) >= 2 and daily_ret.std(ddof=1) > 0:
            sharpe = float((daily_ret.mean() / daily_ret.std(ddof=1)) * np.sqrt(252.0))
        else:
            sharpe = None
        downside = daily_ret[daily_ret < 0]
        if len(downside) >= 2 and downside.std(ddof=1) > 0:
            sortino = float((daily_ret.mean() / downside.std(ddof=1)) * np.sqrt(252.0))
        else:
            sortino = None

        days_span = (
            pd.Timestamp(eq_tmp["timestamp"].iloc[-1]) - pd.Timestamp(eq_tmp["timestamp"].iloc[0])
        ).total_seconds() / 86400.0
        years = days_span / 365.25
        if years >= (1.0 / 12.0) and final_bal > 0 and initial_balance > 0:
            cagr = ((final_bal / initial_balance) ** (1.0 / years) - 1.0) * 100.0
        else:
            cagr = None
    else:
        max_dd_usd = 0.0
        max_dd_pct = 0.0
        sharpe = None
        sortino = None
        cagr = None

    recovery_factor = (net_profit / max_dd_usd) if max_dd_usd > 0 else None

    exit_ts = pd.to_datetime(df_t["exit_time_utc"], utc=True)
    df_t["month"] = exit_ts.dt.strftime("%Y-%m")
    df_t["year"] = exit_ts.dt.strftime("%Y")

    return AnalyticsReport(
        total_trades=total,
        winning_trades=win_cnt,
        losing_trades=loss_cnt,
        breakeven_trades=be_cnt,
        win_rate_pct=round(win_rate, 2),
        initial_balance=round(initial_balance, 2),
        final_balance=round(final_bal, 2),
        net_profit_usd=round(net_profit, 2),
        net_return_pct=round(net_ret_pct, 2),
        gross_profit_usd=round(gross_profit, 2),
        gross_loss_usd=round(gross_loss, 2),
        total_trading_costs_usd=round(total_costs, 2),
        profit_factor=round(profit_factor, 3) if profit_factor is not None else None,
        average_win_usd=round(avg_win, 2),
        average_loss_usd=round(avg_loss, 2),
        average_rr=round(avg_rr, 3) if avg_rr is not None else None,
        average_r_multiple=round(avg_r, 3) if avg_r is not None else None,
        expectancy_usd=round(expectancy_usd, 2),
        expectancy_r=round(expectancy_r, 3) if expectancy_r is not None else None,
        max_drawdown_usd=round(max_dd_usd, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        max_consecutive_wins=max_w_streak,
        max_consecutive_losses=max_l_streak,
        sharpe_ratio=round(sharpe, 3) if sharpe is not None else None,
        sortino_ratio=round(sortino, 3) if sortino is not None else None,
        recovery_factor=round(recovery_factor, 3) if recovery_factor is not None else None,
        cagr_pct=round(cagr, 2) if cagr is not None else None,
        monthly_performance=_group_breakdown(df_t, "month"),
        yearly_performance=_group_breakdown(df_t, "year"),
        session_performance=_group_breakdown(df_t, "session_name"),
        long_vs_short=_group_breakdown(df_t, "direction"),
        instrument_performance=_group_breakdown(df_t, "symbol"),
    )
