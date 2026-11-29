from __future__ import annotations

from zoneinfo import ZoneInfo

import pandas as pd

from config.settings import TIMEFRAME_MINUTES

NY_TZ = ZoneInfo("America/New_York")
LONDON_TZ = ZoneInfo("Europe/London")
TOKYO_TZ = ZoneInfo("Asia/Tokyo")
SYDNEY_TZ = ZoneInfo("Australia/Sydney")


def tag_trading_sessions(timestamps: pd.Series) -> pd.DataFrame:
    """Tag UTC timestamps with DST-aware Forex/Gold trading sessions.

    Sessions:
    - Sydney:   08:00-17:00 Australia/Sydney
    - Tokyo:    09:00-18:00 Asia/Tokyo
    - London:   08:00-17:00 Europe/London
    - New York: 08:00-17:00 America/New_York
    """
    ts = pd.to_datetime(timestamps, utc=True)
    syd_h = ts.dt.tz_convert(SYDNEY_TZ).dt.hour
    tok_h = ts.dt.tz_convert(TOKYO_TZ).dt.hour
    lon_h = ts.dt.tz_convert(LONDON_TZ).dt.hour
    ny_h = ts.dt.tz_convert(NY_TZ).dt.hour

    in_syd = (syd_h >= 8) & (syd_h < 17)
    in_tok = (tok_h >= 9) & (tok_h < 18)
    in_lon = (lon_h >= 8) & (lon_h < 17)
    in_ny = (ny_h >= 8) & (ny_h < 17)

    primary = pd.Series("Off-Hours", index=ts.index, dtype="object")
    primary = primary.mask(in_syd, "Sydney")
    primary = primary.mask(in_tok, "Tokyo")
    primary = primary.mask(in_lon, "London")
    primary = primary.mask(in_ny, "New York")
    primary = primary.mask(in_lon & in_ny, "London-NY Overlap")

    return pd.DataFrame(
        {
            "in_sydney": in_syd.to_numpy(),
            "in_tokyo": in_tok.to_numpy(),
            "in_london": in_lon.to_numpy(),
            "in_new_york": in_ny.to_numpy(),
            "is_london_ny_overlap": (in_lon & in_ny).to_numpy(),
            "primary_session": primary.to_numpy(),
        },
        index=timestamps.index,
    )


def compute_trading_day(timestamps: pd.Series, rollover: str = "ny_close") -> pd.Series:
    """Assign each UTC timestamp to a trading day ('ny_close' 17:00 ET or 'utc' 00:00)."""
    ts = pd.to_datetime(timestamps, utc=True)
    mode = rollover.strip().lower()
    if mode == "utc":
        return ts.dt.normalize()
    if mode == "ny_close":
        # Shift forward 7h in New York time so 17:00 ET becomes 00:00 of the next trading day.
        ny_shifted = ts.dt.tz_convert(NY_TZ) + pd.Timedelta(hours=7)
        return pd.to_datetime(ny_shifted.dt.date)
    raise ValueError(f"Unsupported rollover mode '{rollover}'. Use 'ny_close' or 'utc'.")


def compute_previous_period_levels(
    df: pd.DataFrame,
    rollover: str = "ny_close",
) -> pd.DataFrame:
    """Compute non-look-ahead PDH/PDL and PWH/PWL mapped onto every bar.

    Uses strictly completed prior trading days / weeks so current-bar highs/lows
    never leak into PDH/PDL/PWH/PWL.
    """
    if df.empty:
        return df.copy()

    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    out["trading_day"] = compute_trading_day(out["timestamp"], rollover=rollover)

    daily = (
        out.groupby("trading_day", as_index=False)
        .agg(day_high=("high", "max"), day_low=("low", "min"))
        .sort_values("trading_day")
        .reset_index(drop=True)
    )
    daily["pdh"] = daily["day_high"].shift(1)
    daily["pdl"] = daily["day_low"].shift(1)

    out = out.merge(daily[["trading_day", "pdh", "pdl"]], on="trading_day", how="left")

    iso = out["trading_day"].dt.isocalendar()
    out["trading_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    weekly = (
        out.groupby("trading_week", sort=False, as_index=False)
        .agg(week_high=("high", "max"), week_low=("low", "min"))
    )
    weekly["pwh"] = weekly["week_high"].shift(1)
    weekly["pwl"] = weekly["week_low"].shift(1)

    out = out.merge(weekly[["trading_week", "pwh", "pwl"]], on="trading_week", how="left")
    return out


def synchronize_higher_timeframe(
    ltf_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    htf_timeframe: str,
    columns: list[str] | None = None,
    prefix: str | None = None,
) -> pd.DataFrame:
    """Merge higher-timeframe bars onto lower-timeframe bars with ZERO look-ahead bias.

    An HTF bar opening at `t` with duration `D` is only complete at `t + D`,
    so an LTF bar at `ltf_t` may only read HTF bars where `htf_close_time <= ltf_t`.
    """
    tf = htf_timeframe.strip().lower()
    if tf not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unknown HTF timeframe '{htf_timeframe}'.")
    htf_minutes = TIMEFRAME_MINUTES[tf]
    col_prefix = prefix or f"{tf}_"

    ltf = ltf_df.sort_values("timestamp").copy()
    htf = htf_df.sort_values("timestamp").copy()

    ltf["timestamp"] = pd.to_datetime(ltf["timestamp"], utc=True)
    htf["timestamp"] = pd.to_datetime(htf["timestamp"], utc=True)

    # Bar completion timestamp guarantees no intra-bar future leakage
    htf["_htf_available_at"] = htf["timestamp"] + pd.Timedelta(minutes=htf_minutes)

    target_cols = columns or [c for c in ("open", "high", "low", "close", "volume") if c in htf.columns]
    rename_map = {c: f"{col_prefix}{c}" for c in target_cols}
    htf_ready = htf[["_htf_available_at", *target_cols]].rename(columns=rename_map)

    merged = pd.merge_asof(
        ltf,
        htf_ready.sort_values("_htf_available_at"),
        left_on="timestamp",
        right_on="_htf_available_at",
        direction="backward",
    )
    return merged.drop(columns=["_htf_available_at"])
