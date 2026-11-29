from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from src.core.calculators import CalcResult
from src.core.calculators.risk_calcs import max_drawdown_calc


def win_rate_calc(winning_trades: int, total_trades: int) -> CalcResult:
    """1. Win Rate Calculator."""
    if total_trades <= 0 or winning_trades < 0 or winning_trades > total_trades:
        raise ValueError("Total trades must be positive and 0 <= wins <= total.")
    wr = (winning_trades / total_trades) * 100.0
    return CalcResult(
        name="Win Rate",
        primary_value=round(wr, 2),
        unit="%",
        formula="Win Rate = (Winning Trades / Total Trades) × 100",
        steps=(f"({winning_trades} / {total_trades}) × 100 = {wr:.2f}%",),
        details={"win_rate_pct": round(wr, 2)},
    )


def average_rr_calc(avg_win: float, avg_loss: float) -> CalcResult:
    """2. Average Risk-to-Reward Calculator."""
    if avg_win < 0 or avg_loss <= 0:
        raise ValueError("Average win >= 0 and average loss > 0 required.")
    rr = avg_win / avg_loss
    return CalcResult(
        name="Average Risk-to-Reward",
        primary_value=round(rr, 3),
        unit="R",
        formula="Avg RR = Average Win / |Average Loss|",
        steps=(f"${avg_win:,.2f} / ${avg_loss:,.2f} = {rr:.3f}",),
        details={"average_rr": round(rr, 3)},
    )


def trade_expectancy_calc(win_rate_pct: float, avg_win: float, avg_loss: float) -> CalcResult:
    """3. Trade Expectancy Calculator (monetary & R expectancy)."""
    if not (0 <= win_rate_pct <= 100) or avg_win < 0 or avg_loss <= 0:
        raise ValueError("Invalid win rate / avg win / avg loss.")
    w = win_rate_pct / 100.0
    exp_usd = w * avg_win - (1.0 - w) * avg_loss
    exp_r = exp_usd / avg_loss
    return CalcResult(
        name="Trade Expectancy",
        primary_value=round(exp_usd, 2),
        unit="USD/trade",
        formula="Expectancy = (W × Avg Win) - ((1 - W) × Avg Loss)",
        steps=(
            f"({w:.3f} × ${avg_win:,.2f}) - ({1-w:.3f} × ${avg_loss:,.2f}) = ${exp_usd:+,.2f}/trade ({exp_r:+.3f}R)",
        ),
        details={"expectancy_usd": round(exp_usd, 2), "expectancy_r": round(exp_r, 3)},
    )


def profit_factor_calc(gross_profit: float, gross_loss: float) -> CalcResult:
    """4. Profit Factor Calculator."""
    if gross_profit < 0 or gross_loss <= 0:
        raise ValueError("Gross profit >= 0 and gross loss > 0 required.")
    pf = gross_profit / gross_loss
    warnings = ("Profit factor < 1.0 indicates a net losing strategy.",) if pf < 1.0 else ()
    return CalcResult(
        name="Profit Factor",
        primary_value=round(pf, 3),
        unit="ratio",
        formula="Profit Factor = Gross Profit / |Gross Loss|",
        steps=(f"${gross_profit:,.2f} / ${gross_loss:,.2f} = {pf:.3f}",),
        details={"profit_factor": round(pf, 3)},
        warnings=warnings,
    )


def required_win_rate_calc(reward_to_risk: float) -> CalcResult:
    """5. Required Break-Even Win Rate Calculator."""
    if reward_to_risk <= 0:
        raise ValueError("Reward-to-risk ratio must be positive.")
    req = (1.0 / (1.0 + reward_to_risk)) * 100.0
    return CalcResult(
        name="Required Break-Even Win Rate",
        primary_value=round(req, 2),
        unit="%",
        formula="Required Win Rate = 1 / (1 + RR) × 100",
        steps=(f"1 / (1 + {reward_to_risk:.2f}) × 100 = {req:.2f}%",),
        details={"required_win_rate_pct": round(req, 2)},
    )


def sharpe_sortino_calc(
    period_returns_pct: Sequence[float],
    risk_free_annual_pct: float = 0.0,
    periods_per_year: int = 252,
) -> CalcResult:
    """6. Sharpe Ratio & 7. Sortino Ratio Calculator."""
    rets = np.asarray(period_returns_pct, dtype=float) / 100.0
    if len(rets) < 2:
        raise ValueError("Provide at least 2 period returns.")
    rf_per = (risk_free_annual_pct / 100.0) / periods_per_year
    excess = rets - rf_per
    std_all = float(np.std(excess, ddof=1))
    sharpe = (float(np.mean(excess)) / std_all) * math.sqrt(periods_per_year) if std_all > 0 else 0.0
    downside = excess[excess < 0]
    downside_dev = math.sqrt(float(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    sortino = (float(np.mean(excess)) / downside_dev) * math.sqrt(periods_per_year) if downside_dev > 0 else 0.0
    return CalcResult(
        name="Sharpe & Sortino Ratios",
        primary_value=round(sharpe, 3),
        unit="Sharpe",
        formula="Sharpe = mean(R-Rf)/std(R) × √N; Sortino = mean(R-Rf)/downside_dev × √N",
        steps=(
            f"Mean excess return = {np.mean(excess)*100:.4f}%/period, σ = {std_all*100:.4f}%",
            f"Annualized Sharpe = {sharpe:.3f} | Sortino = {sortino:.3f}",
        ),
        details={"sharpe_ratio": round(sharpe, 3), "sortino_ratio": round(sortino, 3)},
    )


def recovery_factor_calc(net_profit: float, max_drawdown_usd: float) -> CalcResult:
    """8. Recovery Factor Calculator."""
    if max_drawdown_usd <= 0:
        raise ValueError("Max drawdown USD must be positive.")
    rf = net_profit / max_drawdown_usd
    return CalcResult(
        name="Recovery Factor",
        primary_value=round(rf, 3),
        unit="ratio",
        formula="Recovery Factor = Net Profit / Max Drawdown ($)",
        steps=(f"${net_profit:,.2f} / ${max_drawdown_usd:,.2f} = {rf:.3f}",),
        details={"recovery_factor": round(rf, 3)},
    )


def max_consecutive_wins_losses_calc(trade_pnls: Sequence[float]) -> CalcResult:
    """9. Max Consecutive Wins & 10. Max Consecutive Losses Calculator."""
    if not trade_pnls:
        raise ValueError("Provide at least one trade P&L.")
    max_w = max_l = cw = cl = 0
    for p in trade_pnls:
        if p > 0:
            cw += 1; cl = 0; max_w = max(max_w, cw)
        elif p < 0:
            cl += 1; cw = 0; max_l = max(max_l, cl)
        else:
            cw = cl = 0
    return CalcResult(
        name="Consecutive Wins & Losses",
        primary_value=f"{max_w}W / {max_l}L",
        unit="streaks",
        formula="Longest unbroken sequences of PnL > 0 and PnL < 0",
        steps=(f"Scanned {len(trade_pnls)} trades -> Max Win Streak = {max_w}, Max Loss Streak = {max_l}",),
        details={"max_consecutive_wins": max_w, "max_consecutive_losses": max_l},
    )


def cagr_and_equity_growth_calc(
    initial_capital: float,
    final_capital: float,
    years: float,
) -> CalcResult:
    """11. CAGR & 12. Equity Growth Calculator."""
    if initial_capital <= 0 or final_capital <= 0 or years <= 0:
        raise ValueError("Initial capital, final capital, and years must be positive.")
    total_growth = ((final_capital - initial_capital) / initial_capital) * 100.0
    cagr = ((final_capital / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    return CalcResult(
        name="CAGR & Equity Growth",
        primary_value=round(cagr, 2),
        unit="% CAGR",
        formula="CAGR = ((Final / Initial)^(1 / Years) - 1) × 100",
        steps=(
            f"Total Equity Growth = {total_growth:+.2f}% (${initial_capital:,.2f} -> ${final_capital:,.2f})",
            f"Annualized CAGR over {years:.2f} years = {cagr:+.2f}%",
        ),
        details={"cagr_pct": round(cagr, 2), "total_growth_pct": round(total_growth, 2)},
    )
