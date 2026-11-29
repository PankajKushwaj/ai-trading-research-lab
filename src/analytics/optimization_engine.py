from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.core.calculators.advanced_calcs import monte_carlo_simulator
from src.core.instrument_specs import InstrumentRegistry
from src.engine.backtest_engine import BacktestEngine
from src.engine.execution_engine import ExecutionConfig
from src.strategy.indicators import enrich_market_data
from src.strategy.schema import StrategySpec


@dataclass
class OptimizationRow:
    sl_value: float
    tp_value: float
    risk_value: float
    sessions: str
    total_trades: int
    win_rate_pct: float
    net_profit_usd: float
    profit_factor: float
    max_drawdown_pct: float
    expectancy_r: float
    sharpe_ratio: float
    robust_score: float


@dataclass
class WalkForwardFold:
    fold: int
    is_start: str
    is_end: str
    oos_start: str
    oos_end: str
    chosen_sl: float
    chosen_tp: float
    is_net_usd: float
    is_pf: float
    oos_trades: int
    oos_net_usd: float
    oos_pf: float
    oos_dd_pct: float


@dataclass
class OptimizationReport:
    mode: str
    results_table: pd.DataFrame
    recommended_row: dict[str, Any] | None
    walk_forward_folds: list[WalkForwardFold] = field(default_factory=list)
    regime_breakdown: list[dict[str, Any]] = field(default_factory=list)
    monte_carlo_summary: dict[str, Any] = field(default_factory=dict)
    overfitting_warnings: list[str] = field(default_factory=list)


def _compute_robust_score(
    net_profit: float,
    pf: float | None,
    max_dd_pct: float,
    expectancy_r: float | None,
    total_trades: int,
    min_trades: int = 10,
) -> float:
    """Risk-adjusted robustness score (never ranks by raw profit alone)."""
    if total_trades < min_trades:
        return -999.0 + total_trades * 0.1
    exp_r = expectancy_r if expectancy_r is not None else 0.0
    pf_capped = min(pf or 0.0, 4.0)
    dd_penalty = max_dd_pct * 0.03
    return round(exp_r * math.sqrt(total_trades) + (pf_capped - 1.0) - dd_penalty, 4)


def run_parameter_search(
    df: pd.DataFrame,
    base_strategy: StrategySpec,
    sl_values: Sequence[float],
    tp_values: Sequence[float],
    risk_values: Sequence[float] = (1.0,),
    session_sets: Sequence[tuple[str, ...]] = ((),),
    mode: str = "grid",
    n_random_samples: int = 15,
    seed: int = 42,
    initial_balance: float = 10_000.0,
    execution_config: ExecutionConfig | None = None,
    registry: InstrumentRegistry | None = None,
) -> OptimizationReport:
    """Run Grid or Random parameter search with risk-adjusted scoring & overfit checks."""
    if df.empty or len(df) < 60:
        raise ValueError("Need at least 60 candles for optimization.")

    engine = BacktestEngine(registry=registry)
    # Pre-enrich once when strategy params don't alter indicator periods
    prepared_df = enrich_market_data(df)
    combos = list(itertools.product(sl_values, tp_values, risk_values, session_sets))
    if mode.strip().lower() == "random" and len(combos) > n_random_samples:
        rng = np.random.default_rng(seed)
        picks = rng.choice(len(combos), size=n_random_samples, replace=False)
        combos = [combos[int(idx)] for idx in picks]

    rows: list[OptimizationRow] = []
    best_result = None
    best_score = -1e18

    for sl_v, tp_v, rk_v, sess in combos:
        cand_risk = replace(base_strategy.risk, risk_value=float(rk_v), allowed_sessions=tuple(sess))
        cand_strat = replace(base_strategy, sl_value=float(sl_v), tp_value=float(tp_v), risk=cand_risk)
        bt = engine.run(
            df=prepared_df,
            strategy=cand_strat,
            initial_balance=initial_balance,
            execution_config=execution_config,
            prepared=True,
        )
        a = bt.analytics
        score = _compute_robust_score(
            a.net_profit_usd, a.profit_factor, a.max_drawdown_pct, a.expectancy_r, a.total_trades
        )
        rows.append(
            OptimizationRow(
                sl_value=float(sl_v),
                tp_value=float(tp_v),
                risk_value=float(rk_v),
                sessions=", ".join(sess) if sess else "All",
                total_trades=a.total_trades,
                win_rate_pct=a.win_rate_pct,
                net_profit_usd=a.net_profit_usd,
                profit_factor=a.profit_factor or 0.0,
                max_drawdown_pct=a.max_drawdown_pct,
                expectancy_r=a.expectancy_r or 0.0,
                sharpe_ratio=a.sharpe_ratio or 0.0,
                robust_score=score,
            )
        )
        if score > best_score:
            best_score = score
            best_result = bt

    table = pd.DataFrame([r.__dict__ for r in rows]).sort_values("robust_score", ascending=False).reset_index(drop=True)
    rec = table.iloc[0].to_dict() if not table.empty else None

    warnings: list[str] = []
    if rec:
        if rec["total_trades"] < 30:
            warnings.append(
                f"Low sample size warning: top configuration only produced {rec['total_trades']} trades (< 30)."
            )
        if len(table) >= 3:
            # Check parameter stability: compare top score vs median neighbor
            med_pf = float(table["profit_factor"].median())
            if rec["profit_factor"] > max(1.5, med_pf * 1.8):
                warnings.append(
                    "Parameter spike warning: top PF is far above neighborhood median, indicating possible curve-fitting."
                )

    mc_summary: dict[str, Any] = {}
    regime_rows: list[dict[str, Any]] = []
    if best_result is not None and len(best_result.trades) >= 2:
        r_vals = [t.r_multiple for t in best_result.trades if t.r_multiple is not None]
        if len(r_vals) >= 2:
            mc = monte_carlo_simulator(r_vals, initial_balance=initial_balance, risk_pct_per_trade=float(rec["risk_value"]), n_trades=len(r_vals), n_simulations=500, seed=seed)
            mc_summary = {k: v for k, v in mc.details.items() if k != "sample_paths"}

        # Market regime breakdown (Volatility ATR terciles on entry bars)
        atr_clean = prepared_df["atr"].dropna()
        if len(atr_clean) >= 10:
            q1, q2 = float(atr_clean.quantile(0.33)), float(atr_clean.quantile(0.67))
            ts_to_atr = prepared_df.set_index("timestamp")["atr"].to_dict()
            reg_map: dict[str, list[float]] = {"Low Volatility": [], "Normal Volatility": [], "High Volatility": []}
            for t in best_result.trades:
                v = ts_to_atr.get(pd.Timestamp(t.entry_time_utc), np.nan)
                if np.isnan(v):
                    continue
                if v <= q1:
                    reg_map["Low Volatility"].append(t.net_pnl_usd)
                elif v <= q2:
                    reg_map["Normal Volatility"].append(t.net_pnl_usd)
                else:
                    reg_map["High Volatility"].append(t.net_pnl_usd)
            for reg_name, pnls in reg_map.items():
                if pnls:
                    wins = sum(1 for p in pnls if p > 0)
                    regime_rows.append(
                        {
                            "Regime": reg_name,
                            "Trades": len(pnls),
                            "Win Rate %": round((wins / len(pnls)) * 100.0, 2),
                            "Net PnL ($)": round(sum(pnls), 2),
                        }
                    )

    return OptimizationReport(
        mode=mode,
        results_table=table,
        recommended_row=rec,
        regime_breakdown=regime_rows,
        monte_carlo_summary=mc_summary,
        overfitting_warnings=warnings,
    )


def run_walk_forward_analysis(
    df: pd.DataFrame,
    base_strategy: StrategySpec,
    sl_values: Sequence[float],
    tp_values: Sequence[float],
    n_folds: int = 3,
    is_ratio: float = 0.70,
    initial_balance: float = 10_000.0,
    execution_config: ExecutionConfig | None = None,
    registry: InstrumentRegistry | None = None,
) -> tuple[list[WalkForwardFold], list[str]]:
    """Rolling In-Sample -> Out-of-Sample Walk-Forward Analysis."""
    if len(df) < 120 or n_folds < 2:
        raise ValueError("Need at least 120 candles and >= 2 folds for Walk-Forward Analysis.")

    engine = BacktestEngine(registry=registry)
    sorted_df = df.sort_values("timestamp").reset_index(drop=True)
    total_n = len(sorted_df)
    fold_span = total_n // n_folds
    folds: list[WalkForwardFold] = []
    warnings: list[str] = []

    for f_idx in range(n_folds):
        start_i = f_idx * fold_span
        end_i = total_n if f_idx == n_folds - 1 else (f_idx + 1) * fold_span
        split_i = start_i + int((end_i - start_i) * is_ratio)
        is_df = sorted_df.iloc[start_i:split_i].reset_index(drop=True)
        oos_df = sorted_df.iloc[split_i:end_i].reset_index(drop=True)
        if len(is_df) < 40 or len(oos_df) < 20:
            continue

        is_rep = run_parameter_search(
            df=is_df,
            base_strategy=base_strategy,
            sl_values=sl_values,
            tp_values=tp_values,
            mode="grid",
            initial_balance=initial_balance,
            execution_config=execution_config,
            registry=registry,
        )
        if not is_rep.recommended_row:
            continue
        best_sl = float(is_rep.recommended_row["sl_value"])
        best_tp = float(is_rep.recommended_row["tp_value"])

        oos_strat = replace(base_strategy, sl_value=best_sl, tp_value=best_tp)
        oos_bt = engine.run(
            df=oos_df,
            strategy=oos_strat,
            initial_balance=initial_balance,
            execution_config=execution_config,
        )
        oa = oos_bt.analytics
        folds.append(
            WalkForwardFold(
                fold=f_idx + 1,
                is_start=str(is_df["timestamp"].iloc[0])[:10],
                is_end=str(is_df["timestamp"].iloc[-1])[:10],
                oos_start=str(oos_df["timestamp"].iloc[0])[:10],
                oos_end=str(oos_df["timestamp"].iloc[-1])[:10],
                chosen_sl=best_sl,
                chosen_tp=best_tp,
                is_net_usd=float(is_rep.recommended_row["net_profit_usd"]),
                is_pf=float(is_rep.recommended_row["profit_factor"]),
                oos_trades=oa.total_trades,
                oos_net_usd=oa.net_profit_usd,
                oos_pf=oa.profit_factor or 0.0,
                oos_dd_pct=oa.max_drawdown_pct,
            )
        )

    if folds:
        avg_is = np.mean([f.is_net_usd for f in folds])
        avg_oos = np.mean([f.oos_net_usd for f in folds])
        if avg_is > 0 and avg_oos <= 0:
            warnings.append(
                "Overfitting alert: In-Sample optimization was profitable on average, but Out-of-Sample net profit was <= $0."
            )
    return folds, warnings
