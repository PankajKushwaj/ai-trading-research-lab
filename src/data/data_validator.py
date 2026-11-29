from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from config.settings import DEFAULT_EXECUTION_ASSUMPTIONS, TIMEFRAME_MINUTES


@dataclass
class DataQualityReport:
    """Structured historical dataset quality audit report."""

    symbol: str
    timeframe: str
    price_side: str
    total_rows: int
    valid_rows: int
    invalid_rows: int
    duplicate_timestamps: int
    out_of_order_rows: int
    invalid_ohlc_rows: int
    zero_volume_rows: int
    negative_volume_rows: int
    sunday_partial_bars: int
    expected_rollover_gaps: int
    unexpected_gaps: int
    max_gap_minutes: float
    max_gap_timestamp_utc: str | None
    start_utc: str
    end_utc: str
    quality_status: str
    warnings: list[str] = field(default_factory=list)
    checked_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_expected_gap(prev_ts: pd.Timestamp, curr_ts: pd.Timestamp, tf_minutes: int) -> bool:
    """Classify normal FX/Gold market closures (weekends, daily rollover, major holidays)."""
    gap_minutes = (curr_ts - prev_ts).total_seconds() / 60.0

    # Weekend closure: Friday >= 19:00 UTC to Sunday >= 20:00 UTC (or Monday)
    if prev_ts.day_of_week == 4 and curr_ts.day_of_week in (6, 0) and gap_minutes <= 5400:
        return True

    # Daily FX/Gold rollover break around 21:00-23:00 UTC (typically 60-90 mins)
    if tf_minutes < 1440 and gap_minutes <= 130:
        if prev_ts.hour in (20, 21, 22) or curr_ts.hour in (21, 22, 23):
            return True

    # D1 expected weekend gap (Friday -> Sunday/Monday) or 3-day holiday weekend
    if tf_minutes == 1440 and gap_minutes <= 4320:
        if prev_ts.day_of_week in (4, 5) or curr_ts.day_of_week in (6, 0):
            return True

    # Major year-end / Easter holiday closures (~Dec 24-27, Dec 31-Jan 2, Good Friday)
    if (prev_ts.month == 12 and prev_ts.day in (24, 25, 31)) or (
        curr_ts.month == 1 and curr_ts.day in (1, 2)
    ):
        return True
    if prev_ts.day_of_week == 3 and curr_ts.day_of_week == 6 and prev_ts.month in (3, 4):
        return True

    # On M1, thin off-hours minutes with zero ticks are omitted by Dukascopy
    if tf_minutes == 1 and gap_minutes <= 10:
        return True

    return False


def validate_ohlcv(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    price_side: str = "BID",
) -> DataQualityReport:
    """Validate OHLCV integrity without modifying or fabricating market prices."""
    tf = timeframe.strip().lower()
    if tf not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported timeframe '{timeframe}'.")
    tf_minutes = TIMEFRAME_MINUTES[tf]

    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required OHLCV columns: {missing_cols}")

    total_rows = int(len(df))
    if total_rows == 0:
        raise ValueError("Dataset is empty (0 rows).")

    work = df[required].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    na_mask = work.isna().any(axis=1)
    invalid_rows = int(na_mask.sum())
    valid = work.loc[~na_mask].copy()

    if valid.empty:
        raise ValueError("No valid OHLCV rows remain after parsing.")

    dup_count = int(valid["timestamp"].duplicated().sum())
    out_of_order = int((valid["timestamp"].diff().dropna() < pd.Timedelta(0)).sum())

    invalid_ohlc_mask = (
        (valid["high"] < valid["low"])
        | (valid["high"] < valid["open"])
        | (valid["high"] < valid["close"])
        | (valid["low"] > valid["open"])
        | (valid["low"] > valid["close"])
        | (valid["open"] <= 0)
        | (valid["high"] <= 0)
        | (valid["low"] <= 0)
        | (valid["close"] <= 0)
    )
    invalid_ohlc = int(invalid_ohlc_mask.sum())
    zero_vol = int((valid["volume"] == 0).sum())
    neg_vol = int((valid["volume"] < 0).sum())

    ordered = valid.sort_values("timestamp").reset_index(drop=True)
    sunday_partial = int((ordered["timestamp"].dt.day_of_week == 6).sum()) if tf == "d1" else 0

    diffs = ordered["timestamp"].diff()
    threshold = pd.Timedelta(minutes=tf_minutes * 1.5)
    gap_indices = np.where(diffs > threshold)[0]

    expected_gaps = 0
    unexpected_gaps = 0
    max_gap_minutes = 0.0
    max_gap_ts: str | None = None

    ts_arr = ordered["timestamp"]
    for idx in gap_indices:
        prev_ts = ts_arr.iloc[idx - 1]
        curr_ts = ts_arr.iloc[idx]
        gap_min = float((curr_ts - prev_ts).total_seconds() / 60.0)
        if gap_min > max_gap_minutes:
            max_gap_minutes = gap_min
            max_gap_ts = curr_ts.isoformat()
        if _is_expected_gap(prev_ts, curr_ts, tf_minutes):
            expected_gaps += 1
        else:
            unexpected_gaps += 1

    warnings: list[str] = []
    if price_side.upper() in ("BID", "MID"):
        warnings.append(str(DEFAULT_EXECUTION_ASSUMPTIONS["bid_only_disclosure"]))
    if sunday_partial > 0:
        warnings.append(
            f"Contains {sunday_partial} Sunday UTC partial daily bars. Use NY-close "
            "rollover (17:00 ET) for clean PDH/PDL levels."
        )
    if unexpected_gaps > 0:
        warnings.append(
            f"Detected {unexpected_gaps} unexpected mid-week candle gaps (>1.5x timeframe). "
            "Missing candles are preserved as gaps and never fabricated."
        )
    if invalid_rows or dup_count or out_of_order or invalid_ohlc or neg_vol:
        warnings.append(
            f"Structural anomalies detected: invalid={invalid_rows}, dups={dup_count}, "
            f"out_of_order={out_of_order}, invalid_ohlc={invalid_ohlc}, neg_vol={neg_vol}."
        )

    has_critical = any((invalid_rows, dup_count, out_of_order, invalid_ohlc, neg_vol))
    if has_critical:
        status = "ISSUES"
    elif unexpected_gaps > 0 or sunday_partial > 0:
        status = "WARNING"
    else:
        status = "CLEAN"

    return DataQualityReport(
        symbol=symbol.upper(),
        timeframe=tf,
        price_side=price_side.upper(),
        total_rows=total_rows,
        valid_rows=int(len(valid)),
        invalid_rows=invalid_rows,
        duplicate_timestamps=dup_count,
        out_of_order_rows=out_of_order,
        invalid_ohlc_rows=invalid_ohlc,
        zero_volume_rows=zero_vol,
        negative_volume_rows=neg_vol,
        sunday_partial_bars=sunday_partial,
        expected_rollover_gaps=expected_gaps,
        unexpected_gaps=unexpected_gaps,
        max_gap_minutes=round(max_gap_minutes, 2),
        max_gap_timestamp_utc=max_gap_ts,
        start_utc=ordered["timestamp"].iloc[0].isoformat(),
        end_utc=ordered["timestamp"].iloc[-1].isoformat(),
        quality_status=status,
        warnings=warnings,
    )


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Produce a cleaned copy sorted ascending by UTC timestamp without fabricating bars."""
    cols = [c for c in ("timestamp", "open", "high", "low", "close", "volume", "ask_open", "ask_high", "ask_low", "ask_close") if c in df.columns]
    cleaned = df[cols].copy()
    cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], utc=True, errors="coerce")
    for col in cols:
        if col != "timestamp":
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
    valid_ohlc = (
        (cleaned["high"] >= cleaned["low"])
        & (cleaned["high"] >= cleaned["open"])
        & (cleaned["high"] >= cleaned["close"])
        & (cleaned["low"] <= cleaned["open"])
        & (cleaned["low"] <= cleaned["close"])
        & (cleaned["open"] > 0)
        & (cleaned["low"] > 0)
        & (cleaned["volume"] >= 0)
    )
    cleaned = cleaned.loc[valid_ohlc]
    cleaned = cleaned.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    return cleaned.reset_index(drop=True)
