from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from src.core.calculators import CalcResult
from src.core.instrument_specs import InstrumentSpec


def risk_percentage_calc(account_equity: float, monetary_risk: float) -> CalcResult:
    """1. Risk Percentage Calculator."""
    if account_equity <= 0 or monetary_risk < 0:
        raise ValueError("Equity must be positive and risk non-negative.")
    pct = (monetary_risk / account_equity) * 100.0
    warnings = ("Risk > 2% per trade increases drawdown velocity.",) if pct > 2.0 else ()
    return CalcResult(
        name="Risk Percentage",
        primary_value=round(pct, 3),
        unit="%",
        formula="Risk % = (Monetary Risk / Account Equity) × 100",
        steps=(f"({monetary_risk:,.2f} / {account_equity:,.2f}) × 100 = {pct:.3f}%",),
        details={"risk_pct": round(pct, 3)},
        warnings=warnings,
    )


def monetary_risk_calc(account_equity: float, risk_pct: float) -> CalcResult:
    """2. Monetary Risk Calculator."""
    if account_equity <= 0 or risk_pct < 0 or risk_pct > 100:
        raise ValueError("Equity must be positive and risk_pct in [0, 100].")
    usd = account_equity * (risk_pct / 100.0)
    return CalcResult(
        name="Monetary Risk",
        primary_value=round(usd, 2),
        unit="USD",
        formula="Monetary Risk = Account Equity × (Risk % / 100)",
        steps=(f"{account_equity:,.2f} × ({risk_pct:.2f}% / 100) = {usd:,.2f} USD",),
        details={"monetary_risk": round(usd, 2)},
    )


def daily_loss_calc(
    day_start_equity: float,
    max_daily_loss_pct: float,
    realized_pnl_today: float = 0.0,
    floating_pnl: float = 0.0,
) -> CalcResult:
    """3. Daily Loss Calculator."""
    if day_start_equity <= 0 or max_daily_loss_pct <= 0:
        raise ValueError("Day start equity and max daily loss % must be positive.")
    limit_amt = day_start_equity * (max_daily_loss_pct / 100.0)
    floor_eq = day_start_equity - limit_amt
    curr_eq = day_start_equity + realized_pnl_today + floating_pnl
    remaining = curr_eq - floor_eq
    warnings = ("Daily loss limit breached!",) if remaining <= 0 else ()
    return CalcResult(
        name="Daily Loss Allowance",
        primary_value=round(remaining, 2),
        unit="USD remaining",
        formula="Remaining = (Day Start + Realized + Floating) - Day Start × (1 - Limit%)",
        steps=(
            f"Daily loss limit = {limit_amt:,.2f} (Floor equity = {floor_eq:,.2f})",
            f"Current equity = {curr_eq:,.2f} -> Remaining buffer = {remaining:,.2f}",
        ),
        details={"limit_amount": round(limit_amt, 2), "floor_equity": round(floor_eq, 2), "remaining_buffer": round(remaining, 2)},
        warnings=warnings,
    )


def max_drawdown_calc(equity_series: Sequence[float]) -> CalcResult:
    """4. Maximum Drawdown Calculator from equity curve values."""
    arr = np.asarray(equity_series, dtype=float)
    if len(arr) < 2 or np.any(arr <= 0):
        raise ValueError("Provide at least 2 positive equity points.")
    peaks = np.maximum.accumulate(arr)
    dd_usd = peaks - arr
    dd_pct = (dd_usd / peaks) * 100.0
    max_usd = float(np.max(dd_usd))
    max_pct = float(np.max(dd_pct))
    return CalcResult(
        name="Maximum Drawdown",
        primary_value=round(max_pct, 2),
        unit="%",
        formula="Max DD % = max_t ((Peak_t - Equity_t) / Peak_t × 100)",
        steps=(f"Max Drawdown = {max_pct:.2f}% (-${max_usd:,.2f} from running peak)",),
        details={"max_dd_pct": round(max_pct, 2), "max_dd_usd": round(max_usd, 2)},
    )


def recovery_after_drawdown_calc(drawdown_pct: float) -> CalcResult:
    """5. Recovery After Drawdown Calculator."""
    if drawdown_pct < 0 or drawdown_pct >= 100:
        raise ValueError("Drawdown % must be in [0, 100).")
    req_gain = (drawdown_pct / (100.0 - drawdown_pct)) * 100.0
    warnings = ("Drawdowns >= 50% require >= 100% return just to break even.",) if drawdown_pct >= 50 else ()
    return CalcResult(
        name="Recovery After Drawdown",
        primary_value=round(req_gain, 2),
        unit="% gain needed",
        formula="Required Gain % = DD% / (100 - DD%) × 100",
        steps=(f"After a {drawdown_pct:.2f}% drawdown (equity at {100-drawdown_pct:.2f}%), required gain = {drawdown_pct:.2f} / {100-drawdown_pct:.2f} × 100 = {req_gain:.2f}%",),
        details={"required_gain_pct": round(req_gain, 2)},
        warnings=warnings,
    )


def _prob_streak_at_least(p_event: float, streak_len: int, total_trials: int) -> float:
    """Exact Markov DP probability of observing >= streak_len consecutive events in total_trials."""
    if streak_len <= 0:
        return 1.0
    if total_trials < streak_len or p_event <= 0.0:
        return 0.0
    if p_event >= 1.0:
        return 1.0
    # dp[k] = prob of currently having k consecutive losses (0 <= k < streak_len) without hitting streak_len yet
    dp = [0.0] * streak_len
    dp[0] = 1.0
    for _ in range(total_trials):
        nxt = [0.0] * streak_len
        for k in range(streak_len):
            if dp[k] == 0.0:
                continue
            # Win resets streak to 0
            nxt[0] += dp[k] * (1.0 - p_event)
            # Loss advances streak if k + 1 < streak_len
            if k + 1 < streak_len:
                nxt[k + 1] += dp[k] * p_event
        dp = nxt
    no_streak = sum(dp)
    return max(0.0, min(1.0, 1.0 - no_streak))


def consecutive_loss_calc(
    account_equity: float,
    risk_pct_per_trade: float,
    consecutive_losses: int,
    win_rate_pct: float = 45.0,
    sample_trades: int = 100,
    compounding: bool = True,
) -> CalcResult:
    """6. Consecutive Loss Calculator (equity impact + streak probability)."""
    if account_equity <= 0 or risk_pct_per_trade <= 0 or consecutive_losses < 1:
        raise ValueError("Equity, risk_pct, and consecutive_losses must be positive.")
    r = risk_pct_per_trade / 100.0
    if compounding:
        rem_eq = account_equity * ((1.0 - r) ** consecutive_losses)
    else:
        rem_eq = max(0.0, account_equity * (1.0 - r * consecutive_losses))
    dd_pct = ((account_equity - rem_eq) / account_equity) * 100.0
    p_loss = 1.0 - (win_rate_pct / 100.0)
    streak_prob = _prob_streak_at_least(p_loss, consecutive_losses, sample_trades) * 100.0
    return CalcResult(
        name="Consecutive Loss Impact",
        primary_value=round(dd_pct, 2),
        unit="% DD",
        formula="Compounded Equity = E × (1 - r)^n; Exact Markov DP for streak probability",
        steps=(
            f"After {consecutive_losses} losses at {risk_pct_per_trade:.2f}% risk ({'compounded' if compounding else 'fixed'}): Equity = ${rem_eq:,.2f} (-{dd_pct:.2f}%)",
            f"Probability of >= {consecutive_losses} consecutive losses over {sample_trades} trades (WR={win_rate_pct:.1f}%): {streak_prob:.2f}%",
        ),
        details={
            "remaining_equity": round(rem_eq, 2),
            "drawdown_pct": round(dd_pct, 2),
            "streak_probability_pct": round(streak_prob, 2),
        },
    )


def risk_of_ruin_calc(
    win_rate_pct: float,
    avg_rr: float,
    risk_pct_per_trade: float,
    ruin_drawdown_pct: float = 50.0,
) -> CalcResult:
    """7. Analytical Risk of Ruin Calculator for arbitrary Win Rate & Payoff R:R."""
    if not (0 < win_rate_pct < 100) or avg_rr <= 0 or risk_pct_per_trade <= 0 or ruin_drawdown_pct <= 0:
        raise ValueError("All probabilities/ratios/risk inputs must be positive.")
    w = win_rate_pct / 100.0
    expectancy_r = w * avg_rr - (1.0 - w)
    bankroll_units = ruin_drawdown_pct / risk_pct_per_trade

    if expectancy_r <= 0:
        ror_pct = 100.0
        warnings = ("Negative or zero expectancy guarantees eventual ruin over infinite trades.",)
    else:
        # Solve f(x) = (1 - w) + w * x^(1 + avg_rr) - x = 0 on (0, 1) via bisection
        lo, hi = 1e-12, 1.0 - 1e-12
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            val = (1.0 - w) + w * (mid ** (1.0 + avg_rr)) - mid
            if val > 0:
                lo = mid
            else:
                hi = mid
        x_root = 0.5 * (lo + hi)
        ror_pct = (x_root ** bankroll_units) * 100.0
        warnings = ("Risk of ruin exceeds 5% — reduce risk per trade.",) if ror_pct > 5.0 else ()

    return CalcResult(
        name="Risk of Ruin",
        primary_value=round(ror_pct, 4),
        unit="%",
        formula="RoR = x^(Ruin% / Risk%), where (1-W) + W·x^(1+RR) - x = 0",
        steps=(
            f"Expectancy = {expectancy_r:+.3f}R | Effective ruin cushion = {bankroll_units:.1f} losing trades",
            f"Analytical Risk of Ruin (reaching -{ruin_drawdown_pct:.1f}% DD) = {ror_pct:.4f}%",
        ),
        details={"ror_pct": round(ror_pct, 4), "expectancy_r": round(expectancy_r, 4), "risk_units": round(bankroll_units, 2)},
        warnings=warnings,
    )


def compounding_calc(
    initial_capital: float,
    monthly_return_pct: float,
    months: int,
    monthly_contribution: float = 0.0,
) -> CalcResult:
    """8. Account Compounding Calculator."""
    if initial_capital <= 0 or months < 1:
        raise ValueError("Initial capital and months must be positive.")
    r = monthly_return_pct / 100.0
    bal = float(initial_capital)
    curve = [bal]
    for _ in range(months):
        bal = bal * (1.0 + r) + monthly_contribution
        curve.append(bal)
    total_contrib = initial_capital + monthly_contribution * months
    profit = bal - total_contrib
    return CalcResult(
        name="Compounding Growth",
        primary_value=round(bal, 2),
        unit="USD",
        formula="E_t = E_{t-1} × (1 + r_month) + Contribution",
        steps=(
            f"Start = ${initial_capital:,.2f}, Monthly return = {monthly_return_pct:+.2f}%, Months = {months}",
            f"Final Equity = ${bal:,.2f} (Net Gain = ${profit:+,.2f})",
        ),
        details={"final_equity": round(bal, 2), "net_gain": round(profit, 2), "curve": [round(x, 2) for x in curve]},
    )


def max_open_exposure_calc(
    account_equity: float,
    positions: Sequence[Mapping[str, float | str]],
    specs_by_symbol: Mapping[str, InstrumentSpec],
) -> CalcResult:
    """9. Maximum Open Exposure & 10. Portfolio Risk Calculator."""
    if account_equity <= 0:
        raise ValueError("Account equity must be positive.")
    total_notional = 0.0
    total_risk = 0.0
    for pos in positions:
        sym = str(pos["symbol"]).upper()
        lots = float(pos["lots"])
        entry = float(pos["entry_price"])
        sl = float(pos.get("stop_loss", 0.0))
        spec = specs_by_symbol[sym]
        notional = spec.required_margin(lots=lots, price=entry, leverage=1)
        total_notional += notional
        if sl > 0:
            total_risk += spec.value_per_price_move(abs(entry - sl), lots=lots, price=entry)

    eff_lev = total_notional / account_equity
    port_risk_pct = (total_risk / account_equity) * 100.0
    warnings = ("Combined open portfolio risk exceeds 5%.",) if port_risk_pct > 5.0 else ()
    return CalcResult(
        name="Portfolio Risk & Exposure",
        primary_value=round(port_risk_pct, 2),
        unit="% open risk",
        formula="Portfolio Risk % = Σ|Entry_i - SL_i| × Contract_i × Lots_i / Equity × 100",
        steps=(
            f"Total Notional = ${total_notional:,.2f} (Effective Leverage = {eff_lev:.2f}:1)",
            f"Total Uncorrelated Open Risk = ${total_risk:,.2f} ({port_risk_pct:.2f}% of equity)",
        ),
        details={
            "total_notional": round(total_notional, 2),
            "effective_leverage": round(eff_lev, 2),
            "open_risk_usd": round(total_risk, 2),
            "open_risk_pct": round(port_risk_pct, 2),
        },
        warnings=warnings,
    )


def correlation_adjusted_exposure_calc(
    risk_amounts: Sequence[float],
    corr_matrix: Sequence[Sequence[float]],
    account_equity: float,
) -> CalcResult:
    """11. Correlation-Adjusted Portfolio Risk Calculator: sqrt(r^T C r)."""
    r = np.asarray(risk_amounts, dtype=float)
    c = np.asarray(corr_matrix, dtype=float)
    if len(r) == 0 or c.shape != (len(r), len(r)) or account_equity <= 0:
        raise ValueError("Invalid risk vector / correlation matrix dimensions.")
    var_usd = float(r.T @ c @ r)
    adj_risk_usd = math.sqrt(max(0.0, var_usd))
    naive_sum = float(np.sum(np.abs(r)))
    adj_pct = (adj_risk_usd / account_equity) * 100.0
    warnings = (
        "Effective correlated risk approaches naive sum — positions move nearly together."
        if naive_sum > 0 and adj_risk_usd / naive_sum > 0.85 and len(r) > 1
        else ()
    )
    return CalcResult(
        name="Correlation-Adjusted Exposure",
        primary_value=round(adj_risk_usd, 2),
        unit="USD (eff. 1σ risk)",
        formula="Effective Risk = √(rᵀ · Corr · r)",
        steps=(
            f"Naive sum of |risks| = ${naive_sum:,.2f}",
            f"Correlation-adjusted portfolio risk = √({var_usd:,.2f}) = ${adj_risk_usd:,.2f} ({adj_pct:.2f}% of equity)",
        ),
        details={"naive_sum_usd": round(naive_sum, 2), "adjusted_risk_usd": round(adj_risk_usd, 2), "adjusted_risk_pct": round(adj_pct, 2)},
        warnings=warnings,
    )


def optimal_risk_comparison_calc(
    win_rate_pct: float,
    avg_rr: float,
    risk_levels_pct: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 3.0),
) -> CalcResult:
    """12. Optimal Risk Comparison (including Full & Half Kelly Criterion)."""
    if not (0 < win_rate_pct < 100) or avg_rr <= 0:
        raise ValueError("Win rate must be in (0, 100) and RR positive.")
    w = win_rate_pct / 100.0
    kelly_pct = max(0.0, (w - (1.0 - w) / avg_rr) * 100.0)
    half_kelly = kelly_pct * 0.5

    rows = []
    for rp in risk_levels_pct:
        f = rp / 100.0
        # Expected log growth per trade: w * ln(1 + f*RR) + (1-w) * ln(1 - f)
        g = w * math.log(1.0 + f * avg_rr) + (1.0 - w) * math.log(max(1e-9, 1.0 - f))
        ror = risk_of_ruin_calc(win_rate_pct, avg_rr, rp, ruin_drawdown_pct=50.0).primary_value
        rows.append(
            {
                "risk_pct": rp,
                "expected_log_growth_pct": round(g * 100.0, 4),
                "ror_50pct_dd_pct": ror,
            }
        )
    return CalcResult(
        name="Optimal Risk Comparison",
        primary_value=round(half_kelly, 2),
        unit="% (Half-Kelly)",
        formula="Kelly % = (W - (1 - W) / RR) × 100; Growth = W·ln(1+f·RR) + (1-W)·ln(1-f)",
        steps=(
            f"Full Kelly = {kelly_pct:.2f}% | Practical Half-Kelly = {half_kelly:.2f}%",
            "Comparing log-equity growth & 50%-DD Risk of Ruin across candidate risk fractions.",
        ),
        details={"full_kelly_pct": round(kelly_pct, 2), "half_kelly_pct": round(half_kelly, 2), "comparison": rows},
    )
