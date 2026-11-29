from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.core.calculators import CalcResult


def monte_carlo_simulator(
    trade_r_multiples: Sequence[float],
    initial_balance: float = 10_000.0,
    risk_pct_per_trade: float = 1.0,
    n_trades: int = 100,
    n_simulations: int = 1000,
    ruin_dd_pct: float = 20.0,
    seed: int = 42,
) -> CalcResult:
    """1. Monte Carlo Simulator & 5. Trade Expectancy Simulation (reproducible seeded bootstrap)."""
    r_arr = np.asarray(trade_r_multiples, dtype=float)
    if len(r_arr) < 2 or initial_balance <= 0 or risk_pct_per_trade <= 0:
        raise ValueError("Provide >= 2 historical R-multiples and positive balance/risk.")
    rng = np.random.default_rng(seed)
    sampled = rng.choice(r_arr, size=(n_simulations, n_trades), replace=True)
    step_mult = 1.0 + (risk_pct_per_trade / 100.0) * sampled
    step_mult = np.clip(step_mult, 1e-6, None)

    paths = np.empty((n_simulations, n_trades + 1), dtype=float)
    paths[:, 0] = initial_balance
    paths[:, 1:] = initial_balance * np.cumprod(step_mult, axis=1)

    peaks = np.maximum.accumulate(paths, axis=1)
    max_dds = np.max((peaks - paths) / peaks, axis=1) * 100.0
    finals = paths[:, -1]
    ruin_prob = float(np.mean(max_dds >= ruin_dd_pct) * 100.0)

    return CalcResult(
        name="Monte Carlo Simulation",
        primary_value=round(float(np.median(finals)), 2),
        unit="USD median",
        formula="Bootstrap resampling of observed R-multiples across N paths",
        steps=(
            f"Simulated {n_simulations} paths × {n_trades} trades at {risk_pct_per_trade:.2f}% risk (seed={seed})",
            f"Median Final = ${np.median(finals):,.2f} | P5 = ${np.percentile(finals, 5):,.2f} | P95 = ${np.percentile(finals, 95):,.2f}",
            f"Median Max DD = {np.median(max_dds):.2f}% | P95 Max DD = {np.percentile(max_dds, 95):.2f}% | P(DD >= {ruin_dd_pct}%) = {ruin_prob:.2f}%",
        ),
        details={
            "median_final": round(float(np.median(finals)), 2),
            "p5_final": round(float(np.percentile(finals, 5)), 2),
            "p95_final": round(float(np.percentile(finals, 95)), 2),
            "median_max_dd_pct": round(float(np.median(max_dds)), 2),
            "p95_max_dd_pct": round(float(np.percentile(max_dds, 95)), 2),
            "ruin_prob_pct": round(ruin_prob, 2),
            "sample_paths": paths[:30].tolist(),
        },
    )


def risk_of_ruin_simulation(
    win_rate_pct: float,
    avg_rr: float,
    risk_pct_per_trade: float = 1.0,
    target_gain_pct: float = 10.0,
    ruin_dd_pct: float = 10.0,
    n_simulations: int = 2000,
    max_trades: int = 500,
    seed: int = 42,
) -> CalcResult:
    """2. Risk of Ruin Simulation & 6. Strategy Probability Analysis (target vs ruin race)."""
    if not (0 < win_rate_pct < 100) or avg_rr <= 0 or risk_pct_per_trade <= 0:
        raise ValueError("Invalid win rate, RR, or risk %.")
    rng = np.random.default_rng(seed)
    w = win_rate_pct / 100.0
    f = risk_pct_per_trade / 100.0
    target_mult = 1.0 + target_gain_pct / 100.0
    ruin_mult = 1.0 - ruin_dd_pct / 100.0

    draws = rng.random((n_simulations, max_trades))
    outcomes = np.where(draws < w, 1.0 + f * avg_rr, 1.0 - f)

    hit_target = 0
    hit_ruin = 0
    neither = 0
    for row in outcomes:
        eq = 1.0
        decided = False
        for mult in row:
            eq *= mult
            if eq >= target_mult:
                hit_target += 1; decided = True; break
            if eq <= ruin_mult:
                hit_ruin += 1; decided = True; break
        if not decided:
            neither += 1

    p_target = (hit_target / n_simulations) * 100.0
    p_ruin = (hit_ruin / n_simulations) * 100.0
    return CalcResult(
        name="Target vs Ruin Probability Simulation",
        primary_value=round(p_ruin, 2),
        unit="% P(Ruin)",
        formula="First-passage Monte Carlo race between +Target% and -Ruin DD%",
        steps=(
            f"Simulated {n_simulations} runs (max {max_trades} trades, WR={win_rate_pct:.1f}%, RR={avg_rr:.2f}, Risk={risk_pct_per_trade:.2f}%)",
            f"Hit +{target_gain_pct:.1f}% Target first: {p_target:.2f}% | Hit -{ruin_dd_pct:.1f}% Ruin first: {p_ruin:.2f}% | Unresolved: {(neither/n_simulations)*100:.2f}%",
        ),
        details={"p_target_pct": round(p_target, 2), "p_ruin_pct": round(p_ruin, 2), "p_unresolved_pct": round((neither / n_simulations) * 100.0, 2)},
    )


def position_sizing_comparison(
    trade_r_multiples: Sequence[float],
    initial_balance: float = 10_000.0,
    fixed_pct: float = 1.0,
    fixed_usd: float = 100.0,
    win_rate_pct: float = 45.0,
    avg_rr: float = 2.0,
) -> CalcResult:
    """3. Position Sizing Comparison (Fixed Fractional vs Fixed USD vs Half-Kelly)."""
    r_arr = np.asarray(trade_r_multiples, dtype=float)
    if len(r_arr) == 0 or initial_balance <= 0:
        raise ValueError("Provide trade R-multiples and positive initial balance.")
    w = win_rate_pct / 100.0
    half_kelly_pct = max(0.25, ((w - (1.0 - w) / avg_rr) * 100.0) * 0.5)

    def _run_fractional(pct: float) -> dict[str, float]:
        eq = initial_balance
        peak = eq
        max_dd = 0.0
        for r in r_arr:
            eq = max(1e-6, eq * (1.0 + (pct / 100.0) * r))
            peak = max(peak, eq)
            max_dd = max(max_dd, (peak - eq) / peak * 100.0)
        return {"final_equity": round(eq, 2), "return_pct": round((eq / initial_balance - 1.0) * 100.0, 2), "max_dd_pct": round(max_dd, 2)}

    def _run_fixed_usd(usd: float) -> dict[str, float]:
        eq = initial_balance
        peak = eq
        max_dd = 0.0
        for r in r_arr:
            eq = max(1e-6, eq + usd * r)
            peak = max(peak, eq)
            max_dd = max(max_dd, (peak - eq) / peak * 100.0)
        return {"final_equity": round(eq, 2), "return_pct": round((eq / initial_balance - 1.0) * 100.0, 2), "max_dd_pct": round(max_dd, 2)}

    comp = {
        f"Fixed {fixed_pct:.2f}%": _run_fractional(fixed_pct),
        f"Fixed ${fixed_usd:,.0f}": _run_fixed_usd(fixed_usd),
        f"Half-Kelly ({half_kelly_pct:.2f}%)": _run_fractional(half_kelly_pct),
    }
    best_model = max(comp.items(), key=lambda kv: kv[1]["final_equity"])[0]
    return CalcResult(
        name="Position Sizing Comparison",
        primary_value=best_model,
        unit="highest final",
        formula="Replay identical R-sequence under Fixed %, Fixed USD, and Half-Kelly",
        steps=tuple(f"{k}: Final=${v['final_equity']:,.2f} ({v['return_pct']:+.2f}%), MaxDD={v['max_dd_pct']:.2f}%" for k, v in comp.items()),
        details={"comparison": comp},
    )


def portfolio_correlation_matrix_calc(returns_df: pd.DataFrame) -> CalcResult:
    """4. Portfolio Correlation Matrix from aligned return series."""
    if returns_df.empty or returns_df.shape[1] < 2:
        raise ValueError("Need at least 2 aligned instrument return columns.")
    corr = returns_df.corr().round(4)
    return CalcResult(
        name="Portfolio Correlation Matrix",
        primary_value=f"{corr.shape[0]}×{corr.shape[1]}",
        unit="pairs",
        formula="Pearson correlation ρ(R_i, R_j) over overlapping historical returns",
        steps=(f"Computed correlation matrix over {len(returns_df)} aligned bars across {', '.join(corr.columns)}.",),
        details={"matrix": corr.to_dict(), "dataframe": corr},
    )
