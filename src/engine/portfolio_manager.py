from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import pandas as pd

from src.analytics.analytics import AnalyticsReport, compute_performance_analytics
from src.core.instrument_specs import InstrumentRegistry
from src.data.data_manager import DataManager
from src.engine.backtest_engine import BacktestEngine, BacktestResult
from src.engine.execution_engine import ClosedTrade, ExecutionConfig
from src.strategy.schema import StrategySpec


@dataclass
class PortfolioBacktestResult:
    """Combined multi-instrument backtest + individual instrument reports."""

    symbols: list[str]
    per_instrument: dict[str, BacktestResult]
    all_trades: list[ClosedTrade]
    combined_equity_curve: pd.DataFrame
    combined_analytics: AnalyticsReport


class MultiInstrumentPortfolioRunner:
    """Runs a strategy specification across multiple instruments and aggregates portfolio metrics."""

    def __init__(
        self,
        data_mgr: DataManager | None = None,
        registry: InstrumentRegistry | None = None,
    ) -> None:
        self.data_mgr = data_mgr or DataManager()
        self.registry = registry or InstrumentRegistry()
        self.engine = BacktestEngine(registry=self.registry)

    def run_portfolio(
        self,
        base_strategy: StrategySpec,
        symbols: Sequence[str],
        timeframe: str,
        start_utc: str,
        end_utc: str,
        initial_balance: float = 10_000.0,
        broker_profile: str | None = None,
        use_ltf_m1: bool = False,
        execution_overrides: ExecutionConfig | None = None,
    ) -> PortfolioBacktestResult:
        """Backtest each instrument individually and aggregate combined portfolio equity."""
        if not symbols:
            raise ValueError("Select at least one instrument for portfolio testing.")

        per_inst: dict[str, BacktestResult] = {}
        all_trades: list[ClosedTrade] = []
        eq_frames: list[pd.Series] = []

        for sym in symbols:
            sym_u = sym.strip().upper()
            df = self.data_mgr.load_candles(sym_u, timeframe, start_utc=start_utc, end_utc=end_utc)
            if df.empty or len(df) < 30:
                continue

            ltf_df = None
            if use_ltf_m1 and timeframe != "m1":
                try:
                    ltf_df = self.data_mgr.load_candles(sym_u, "m1", start_utc=start_utc, end_utc=end_utc)
                except FileNotFoundError:
                    ltf_df = None

            htf_data = {}
            for htf_tf in base_strategy.higher_timeframes:
                try:
                    htf_data[htf_tf] = self.data_mgr.load_candles(sym_u, htf_tf, start_utc=start_utc, end_utc=end_utc)
                except FileNotFoundError:
                    pass

            strat_sym = replace(base_strategy, symbol=sym_u, timeframe=timeframe)
            res = self.engine.run(
                df=df,
                strategy=strat_sym,
                initial_balance=initial_balance,
                broker_profile=broker_profile,
                execution_config=execution_overrides,
                ltf_df=ltf_df,
                htf_data=htf_data or None,
            )
            per_inst[sym_u] = res
            all_trades.extend(res.trades)
            if not res.equity_curve.empty:
                pnl_curve = res.equity_curve.set_index("timestamp")["equity"] - initial_balance
                eq_frames.append(pnl_curve.rename(sym_u))

        if not per_inst:
            raise ValueError("No instruments had sufficient historical candles in the selected date range.")

        all_trades.sort(key=lambda t: t.exit_time_utc)

        if eq_frames:
            combined_pnl = pd.concat(eq_frames, axis=1, sort=True).ffill().fillna(0.0).sum(axis=1)
            comb_eq = initial_balance + combined_pnl
            eq_df = pd.DataFrame({"timestamp": comb_eq.index, "equity": comb_eq.values, "balance": comb_eq.values})
            eq_df["peak_equity"] = eq_df["equity"].cummax()
            eq_df["drawdown_usd"] = eq_df["peak_equity"] - eq_df["equity"]
            eq_df["drawdown_pct"] = (eq_df["drawdown_usd"] / eq_df["peak_equity"].replace(0.0, np.nan)) * 100.0
        else:
            eq_df = pd.DataFrame()

        comb_analytics = compute_performance_analytics(
            trades=all_trades,
            equity_curve=eq_df,
            initial_balance=initial_balance,
        )
        return PortfolioBacktestResult(
            symbols=list(per_inst.keys()),
            per_instrument=per_inst,
            all_trades=all_trades,
            combined_equity_curve=eq_df,
            combined_analytics=comb_analytics,
        )
