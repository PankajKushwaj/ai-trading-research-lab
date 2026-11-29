from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from config.settings import SUPPORTED_INSTRUMENTS
from src.core.instrument_specs import InstrumentRegistry
from src.data.data_manager import DataManager


@dataclass
class CorrelationReport:
    """Statistical return correlation report across selected instruments & period."""

    symbols: list[str]
    start_utc: str
    end_utc: str
    sample_days: int
    correlation_matrix: pd.DataFrame
    returns_df: pd.DataFrame
    disclosure: str = (
        "Statistical correlation measures historical return co-movement only. "
        "It differs from actual directional USD exposure and does NOT guarantee future price movement."
    )


@dataclass
class USDExposureAnalysis:
    """Directional currency exposure & correlation-risk check for open/planned positions."""

    gross_notional_usd: float
    net_usd_exposure_usd: float
    net_usd_direction: str
    currency_exposures_usd: dict[str, float]
    correlated_warnings: list[str] = field(default_factory=list)
    disclosure: str = (
        "Actual USD exposure reflects contractual currency legs of your open positions; "
        "statistical correlation measures historical price co-movement."
    )


def compute_returns_correlation(
    data_mgr: DataManager,
    symbols: Sequence[str] | None = None,
    timeframe: str = "d1",
    start_utc: str | None = None,
    end_utc: str | None = None,
) -> CorrelationReport:
    """Compute aligned return correlation matrix from real historical datasets."""
    target_syms = list(symbols or SUPPORTED_INSTRUMENTS)
    series_map: dict[str, pd.Series] = {}

    for sym in target_syms:
        try:
            df = data_mgr.load_candles(sym, timeframe, start_utc=start_utc, end_utc=end_utc)
        except FileNotFoundError:
            continue
        if df.empty or len(df) < 10:
            continue
        tmp = df.copy()
        tmp["day"] = pd.to_datetime(tmp["timestamp"], utc=True).dt.normalize()
        daily_close = tmp.groupby("day")["close"].last().sort_index()
        rets = daily_close.pct_change().dropna()
        if not rets.empty:
            series_map[sym] = rets

    if len(series_map) < 2:
        raise ValueError("Need at least 2 instruments with overlapping historical data.")

    aligned = pd.DataFrame(series_map).dropna()
    if len(aligned) < 5:
        raise ValueError("Insufficient overlapping historical bars in selected date range.")

    corr_mat = aligned.corr().round(4)
    return CorrelationReport(
        symbols=list(aligned.columns),
        start_utc=pd.Timestamp(aligned.index.min()).isoformat(),
        end_utc=pd.Timestamp(aligned.index.max()).isoformat(),
        sample_days=int(len(aligned)),
        correlation_matrix=corr_mat,
        returns_df=aligned,
    )


def compute_rolling_correlations(
    returns_df: pd.DataFrame,
    symbol_a: str,
    symbol_b: str,
    windows: Sequence[int] = (20, 50, 100),
) -> pd.DataFrame:
    """Compute rolling 20-day, 50-day, and 100-day correlations between two instruments."""
    if symbol_a not in returns_df.columns or symbol_b not in returns_df.columns:
        raise KeyError(f"Both {symbol_a} and {symbol_b} must be present in aligned returns.")

    out = pd.DataFrame(index=returns_df.index)
    for w in windows:
        if len(returns_df) >= w:
            out[f"corr_{w}d"] = returns_df[symbol_a].rolling(window=w, min_periods=w).corr(returns_df[symbol_b])
        else:
            out[f"corr_{w}d"] = np.nan
    return out


def analyze_portfolio_usd_exposure(
    positions: Sequence[Mapping[str, float | str]],
    registry: InstrumentRegistry,
    corr_matrix: pd.DataFrame | None = None,
    corr_warning_threshold: float = 0.70,
) -> USDExposureAnalysis:
    """Decompose open/planned positions into directional USD & base/quote exposures."""
    ccy_exp: dict[str, float] = {}
    gross_notional = 0.0
    signed_usd_by_pos: list[tuple[str, str, float]] = []

    for pos in positions:
        sym = str(pos["symbol"]).strip().upper()
        direction = str(pos["direction"]).strip().lower()
        lots = float(pos["lots"])
        price = float(pos["price"])
        if lots <= 0 or price <= 0:
            continue

        spec = registry.get(sym)
        notional_usd = spec.required_margin(lots=lots, price=price, leverage=1)
        gross_notional += notional_usd

        is_long = direction in ("long", "buy")
        # Long base / short quote (or reverse when short)
        base_sign = 1.0 if is_long else -1.0
        quote_sign = -base_sign

        ccy_exp[spec.base_currency] = ccy_exp.get(spec.base_currency, 0.0) + base_sign * notional_usd
        ccy_exp[spec.quote_currency] = ccy_exp.get(spec.quote_currency, 0.0) + quote_sign * notional_usd

        # Determine directional USD sign
        usd_sign = quote_sign if spec.quote_currency == "USD" else (base_sign if spec.base_currency == "USD" else 0.0)
        signed_usd_by_pos.append((sym, direction, usd_sign * notional_usd))

    net_usd = ccy_exp.get("USD", 0.0)
    if net_usd > 1.0:
        usd_dir = "NET LONG USD"
    elif net_usd < -1.0:
        usd_dir = "NET SHORT USD"
    else:
        usd_dir = "USD NEUTRAL"

    warnings: list[str] = []
    # Check correlated directional stacking across pairs
    if corr_matrix is not None and len(positions) >= 2:
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                s1 = str(positions[i]["symbol"]).upper()
                d1 = str(positions[i]["direction"]).lower()
                s2 = str(positions[j]["symbol"]).upper()
                d2 = str(positions[j]["direction"]).lower()
                if s1 == s2:
                    continue
                if s1 in corr_matrix.index and s2 in corr_matrix.columns:
                    rho = float(corr_matrix.loc[s1, s2])
                    same_dir = (d1 in ("long", "buy")) == (d2 in ("long", "buy"))
                    if rho >= corr_warning_threshold and same_dir:
                        warnings.append(
                            f"Positive correlation warning: {s1} ({d1.upper()}) and {s2} ({d2.upper()}) "
                            f"have ρ = {rho:+.2f}, compounding directional exposure."
                        )
                    elif rho <= -corr_warning_threshold and not same_dir:
                        warnings.append(
                            f"Inverse correlation stacking warning: {s1} ({d1.upper()}) and {s2} ({d2.upper()}) "
                            f"have ρ = {rho:+.2f} with opposite directions, amplifying effective bet."
                        )

    return USDExposureAnalysis(
        gross_notional_usd=round(gross_notional, 2),
        net_usd_exposure_usd=round(net_usd, 2),
        net_usd_direction=usd_dir,
        currency_exposures_usd={k: round(v, 2) for k, v in sorted(ccy_exp.items())},
        correlated_warnings=warnings,
    )
