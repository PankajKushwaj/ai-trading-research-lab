from __future__ import annotations

import hashlib
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from config.settings import (
    RAW_DUKA_CACHE_DIR,
    RAW_DUKA_DATA_DIR,
    READONLY_XAUUSD_DATA_DIR,
    SUPPORTED_TIMEFRAMES,
)

TIMEFRAME_SPEC: dict[str, tuple[int, str]] = {
    "m1": (1, "MINUTE"),
    "m5": (5, "MINUTE"),
    "m15": (15, "MINUTE"),
    "m30": (30, "MINUTE"),
    "h1": (1, "HOUR"),
    "h4": (4, "HOUR"),
    "d1": (1, "DAY"),
}

DUKA_EXPLICIT_INSTRUMENTS: dict[str, str] = {
    "XAUUSD": "I_XAU_USD",
}


def compute_file_sha256(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute SHA-256 checksum without loading huge CSVs fully into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def load_ohlcv_csv(
    path: Path,
    source_timezone: str = "UTC",
    default_price_side: str = "BID",
) -> tuple[pd.DataFrame, str]:
    """Load Dukascopy or standard OHLCV CSV into canonical UTC column schema.

    Preserves original CSV untouched. Detects bid/ask columns when present.
    """
    df = pd.read_csv(path)
    lower_map = {c.strip().lower(): c for c in df.columns}

    # Timestamp column detection (either single column or Date + Time pair)
    ts_col = None
    for cand in ("timestamp", "datetime", "date", "time"):
        if cand in lower_map:
            ts_col = lower_map[cand]
            break

    if ts_col is None:
        raise ValueError(f"Could not find timestamp/date column in {path.name}: {list(df.columns)}")

    if "date" in lower_map and "time" in lower_map and lower_map["date"] != lower_map["time"]:
        raw_ts = df[lower_map["date"]].astype(str).str.strip() + " " + df[lower_map["time"]].astype(str).str.strip()
    else:
        raw_ts = df[ts_col]

    parsed_ts = pd.to_datetime(raw_ts, errors="coerce")
    if parsed_ts.dt.tz is None:
        parsed_ts = parsed_ts.dt.tz_localize(source_timezone).dt.tz_convert("UTC")
    else:
        parsed_ts = parsed_ts.dt.tz_convert("UTC")

    def _find_col(*names: str) -> str | None:
        for n in names:
            if n in lower_map:
                return lower_map[n]
        return None

    o_col = _find_col("open", "bid_open", "bidopen")
    h_col = _find_col("high", "bid_high", "bidhigh")
    l_col = _find_col("low", "bid_low", "bidlow")
    c_col = _find_col("close", "bid_close", "bidclose")
    v_col = _find_col("volume", "tick_volume", "tickvol", "vol")

    if not all((o_col, h_col, l_col, c_col)):
        raise ValueError(f"Missing OHLC columns in {path.name}: {list(df.columns)}")

    out = pd.DataFrame(
        {
            "timestamp": parsed_ts,
            "open": pd.to_numeric(df[o_col], errors="coerce"),
            "high": pd.to_numeric(df[h_col], errors="coerce"),
            "low": pd.to_numeric(df[l_col], errors="coerce"),
            "close": pd.to_numeric(df[c_col], errors="coerce"),
            "volume": pd.to_numeric(df[v_col], errors="coerce") if v_col else 0.0,
        }
    )

    ao_col = _find_col("ask_open", "askopen")
    ah_col = _find_col("ask_high", "askhigh")
    al_col = _find_col("ask_low", "asklow")
    ac_col = _find_col("ask_close", "askclose")
    if all((ao_col, ah_col, al_col, ac_col)):
        out["ask_open"] = pd.to_numeric(df[ao_col], errors="coerce")
        out["ask_high"] = pd.to_numeric(df[ah_col], errors="coerce")
        out["ask_low"] = pd.to_numeric(df[al_col], errors="coerce")
        out["ask_close"] = pd.to_numeric(df[ac_col], errors="coerce")
        price_side = "BID_ASK"
    else:
        price_side = default_price_side.upper()

    return out, price_side


def save_cleaned_parquet(df: pd.DataFrame, target_path: Path) -> Path:
    """Save cleaned OHLCV dataframe as zstd/snappy compressed Parquet."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target_path, index=False, engine="pyarrow", compression="snappy")
    return target_path


def load_cleaned_parquet(
    path: Path,
    start_utc: str | pd.Timestamp | None = None,
    end_utc: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load cleaned Parquet with optional PyArrow predicate pushdown and safe fallback."""
    s_ts: pd.Timestamp | None = None
    e_ts: pd.Timestamp | None = None
    filters = []
    if start_utc is not None:
        s_ts = pd.Timestamp(start_utc)
        if s_ts.tzinfo is None:
            s_ts = s_ts.tz_localize("UTC")
        filters.append(("timestamp", ">=", s_ts))
    if end_utc is not None:
        e_ts = pd.Timestamp(end_utc)
        if e_ts.tzinfo is None:
            e_ts = e_ts.tz_localize("UTC")
        filters.append(("timestamp", "<=", e_ts))

    if filters:
        try:
            return pd.read_parquet(path, engine="pyarrow", filters=filters)
        except (ImportError, ValueError):
            pass

    df = pd.read_parquet(path, engine="pyarrow")
    if s_ts is not None:
        df = df.loc[df["timestamp"] >= s_ts]
    if e_ts is not None:
        df = df.loc[df["timestamp"] <= e_ts]
    return df.reset_index(drop=True)


class DukascopyFetcher:
    """Downloads Dukascopy historical BID OHLCV feeds into E:\\trade back\\data_store\\raw."""

    def __init__(
        self,
        raw_dir: Path | None = None,
        cache_dir: Path | None = None,
        readonly_dir: Path | None = None,
    ) -> None:
        self.raw_dir = Path(raw_dir or RAW_DUKA_DATA_DIR)
        self.cache_dir = Path(cache_dir or RAW_DUKA_CACHE_DIR)
        self.readonly_dir = Path(readonly_dir or READONLY_XAUUSD_DATA_DIR)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _import_duka():
        import dukascopy_python
        from dukascopy_python import instruments as dq_instruments

        return dukascopy_python, dq_instruments

    def resolve_instrument(self, symbol: str) -> str:
        _, dq_instruments = self._import_duka()
        sym = symbol.strip().upper()
        if sym in DUKA_EXPLICIT_INSTRUMENTS:
            val = getattr(dq_instruments, DUKA_EXPLICIT_INSTRUMENTS[sym], None)
            if val:
                return val
        for name, value in vars(dq_instruments).items():
            if (name.startswith("INSTRUMENT_") or name.startswith("I_")) and isinstance(value, str):
                if value.replace("/", "").replace("-", "").upper() == sym:
                    return value
        raise ValueError(f"Unsupported Dukascopy instrument '{symbol}'.")

    def resolve_interval(self, timeframe: str):
        dukascopy_python, _ = self._import_duka()
        tf = timeframe.strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe '{timeframe}'.")
        interval_val, unit_name = TIMEFRAME_SPEC[tf]
        time_unit = getattr(dukascopy_python.TimeUnit, unit_name)
        return interval_val, time_unit

    def resolve_bid_side(self):
        dukascopy_python, _ = self._import_duka()
        return dukascopy_python.OfferSide.BID

    def existing_dataset_files(self, symbol: str, timeframe: str) -> list[Path]:
        """Check both read-only legacy folder and new raw folder to avoid duplicates."""
        sym = symbol.strip().upper()
        tf = timeframe.strip().lower()
        matches: list[Path] = []
        if self.readonly_dir.exists():
            matches.extend(sorted(self.readonly_dir.glob(f"{sym}_{tf}_*.csv")))
        if self.raw_dir.exists():
            matches.extend(sorted(self.raw_dir.glob(f"{sym}_{tf}_*.csv")))
        return matches

    @staticmethod
    def _chunks(start_ts: pd.Timestamp, end_ts: pd.Timestamp, timeframe: str):
        tf = timeframe.strip().lower()
        # Use yearly chunks for D1/H4/H1/M30/M15 (fast HTTP + clean resume), 6-month for M5, monthly for M1
        if tf in ("d1", "h4", "h1", "m30", "m15"):
            current = pd.Timestamp(year=start_ts.year, month=1, day=1, tz="UTC")
            step = pd.DateOffset(years=1)
        elif tf == "m5":
            q_month = 1 if start_ts.month <= 6 else 7
            current = pd.Timestamp(year=start_ts.year, month=q_month, day=1, tz="UTC")
            step = pd.DateOffset(months=6)
        else:
            current = pd.Timestamp(year=start_ts.year, month=start_ts.month, day=1, tz="UTC")
            step = pd.DateOffset(months=1)
        while current < end_ts:
            nxt = current + step
            yield max(current, start_ts), min(nxt, end_ts)
            current = nxt

    def _fetch_with_retry(
        self,
        instrument: str,
        interval,
        side,
        chunk_start: pd.Timestamp,
        chunk_end: pd.Timestamp,
        max_retries: int = 5,
    ) -> pd.DataFrame:
        dukascopy_python, _ = self._import_duka()
        interval_val, time_unit = interval
        delay = 2.0
        for attempt in range(1, max_retries + 1):
            try:
                candles = list(
                    dukascopy_python.fetch_candles(
                        instrument,
                        interval_val,
                        time_unit,
                        side,
                        chunk_start.tz_convert("UTC").to_pydatetime(),
                        chunk_end.tz_convert("UTC").to_pydatetime(),
                    )
                )
                if not candles:
                    return pd.DataFrame()
                df = dukascopy_python.to_dataframe(candles)
                if df is None or len(df) == 0:
                    return pd.DataFrame()
                keep_cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
                return df[keep_cols].copy()
            except Exception:
                if attempt >= max_retries:
                    raise
                time.sleep(min(delay, 45.0) + random.uniform(0.1, 0.8))
                delay *= 2.0
        return pd.DataFrame()

    def download(
        self,
        symbol: str,
        timeframe: str,
        start_date: str = "2003-01-01",
        end_date: str | None = None,
        skip_if_exists: bool = True,
        progress_cb: Callable[[str], None] | None = None,
    ) -> Path:
        """Fetch maximum available Dukascopy BID OHLCV history and save clean CSV."""
        sym = symbol.strip().upper()
        tf = timeframe.strip().lower()

        if skip_if_exists:
            existing = self.existing_dataset_files(sym, tf)
            if existing:
                if progress_cb:
                    progress_cb(f"{sym} {tf.upper()}: skipped (already present at {existing[0]})")
                return existing[0]

        instrument = self.resolve_instrument(sym)
        interval = self.resolve_interval(tf)
        side = self.resolve_bid_side()

        start_ts = pd.Timestamp(start_date, tz="UTC")
        if end_date:
            end_ts = pd.Timestamp(end_date, tz="UTC")
        else:
            end_ts = pd.Timestamp(datetime.now(timezone.utc).strftime("%Y-%m-%d"), tz="UTC")

        frames: list[pd.DataFrame] = []
        for c_start, c_end in self._chunks(start_ts, end_ts, tf):
            if tf in ("d1", "h4", "h1", "m30", "m15"):
                tag = c_start.strftime("%Y")
            elif tf == "m5":
                half = "H1" if c_start.month <= 6 else "H2"
                tag = f"{c_start.strftime('%Y')}-{half}"
            else:
                tag = c_start.strftime("%Y-%m")
            cache_file = self.cache_dir / f"{sym}_{tf}_{tag}.parquet"
            if cache_file.exists():
                chunk_df = pd.read_parquet(cache_file)
                if not chunk_df.empty:
                    frames.append(chunk_df)
                continue

            chunk_df = self._fetch_with_retry(instrument, interval, side, c_start, c_end)
            if chunk_df is not None and not chunk_df.empty:
                chunk_df.to_parquet(cache_file, compression="snappy")
                frames.append(chunk_df)
                if progress_cb:
                    progress_cb(f"{sym} {tf.upper()} {tag}: {len(chunk_df)} rows")
            else:
                # Write empty marker parquet so empty early-2000s periods aren't re-fetched
                pd.DataFrame(columns=["open", "high", "low", "close", "volume"]).to_parquet(cache_file)
            time.sleep(0.35)

        non_empty = [f for f in frames if not f.empty]
        if not non_empty:
            raise RuntimeError(f"No data returned by Dukascopy for {sym} {tf.upper()}.")

        combined = pd.concat(non_empty)
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        rename = {
            c: c.capitalize()
            for c in combined.columns
            if c.lower() in ("open", "high", "low", "close", "volume")
        }
        combined = combined.rename(columns=rename)
        combined.index.name = "Date"
        try:
            combined.index = combined.index.tz_localize(None)
        except (TypeError, AttributeError):
            pass

        actual_start = pd.Timestamp(combined.index.min()).strftime("%Y%m%d")
        actual_end = pd.Timestamp(combined.index.max()).strftime("%Y%m%d")
        out_path = self.raw_dir / f"{sym}_{tf}_{actual_start}_{actual_end}.csv"
        combined.to_csv(out_path)
        if progress_cb:
            progress_cb(f"Saved {sym} {tf.upper()}: {len(combined)} rows -> {out_path.name}")
        return out_path
