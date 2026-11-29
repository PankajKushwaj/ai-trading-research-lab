from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import (
    CLEANED_DATA_DIR,
    RAW_DUKA_DATA_DIR,
    READONLY_XAUUSD_DATA_DIR,
    SUPPORTED_INSTRUMENTS,
    SUPPORTED_TIMEFRAMES,
)
from src.core.database_manager import DatabaseManager
from src.data.data_loader import (
    compute_file_sha256,
    load_cleaned_parquet,
    load_ohlcv_csv,
    save_cleaned_parquet,
)
from src.data.data_validator import DataQualityReport, clean_ohlcv, validate_ohlcv


def parse_symbol_timeframe_from_name(path: Path) -> tuple[str, str] | None:
    """Extract (SYMBOL, timeframe) from standard `<SYM>_<tf>_*.csv` filenames."""
    parts = path.stem.split("_")
    if len(parts) < 2:
        return None
    sym = parts[0].upper()
    tf = parts[1].lower()
    if sym in SUPPORTED_INSTRUMENTS and tf in SUPPORTED_TIMEFRAMES:
        return sym, tf
    return None


class DataManager:
    """Discovers, validates, cleans, caches, and serves historical market datasets."""

    def __init__(
        self,
        db: DatabaseManager | None = None,
        readonly_dir: Path | None = None,
        raw_dir: Path | None = None,
        cleaned_dir: Path | None = None,
    ) -> None:
        self.db = db or DatabaseManager()
        self.readonly_dir = Path(readonly_dir or READONLY_XAUUSD_DATA_DIR)
        self.raw_dir = Path(raw_dir or RAW_DUKA_DATA_DIR)
        self.cleaned_dir = Path(cleaned_dir or CLEANED_DATA_DIR)
        self.cleaned_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def discover_raw_files(self) -> list[tuple[Path, str, str, bool]]:
        """Discover CSV files across read-only XAUUSD source and new raw directory."""
        discovered: dict[tuple[str, str], tuple[Path, str, str, bool]] = {}

        if self.readonly_dir.exists():
            for csv_path in sorted(self.readonly_dir.glob("*.csv")):
                parsed = parse_symbol_timeframe_from_name(csv_path)
                if parsed:
                    discovered[parsed] = (csv_path, parsed[0], parsed[1], True)

        if self.raw_dir.exists():
            for csv_path in sorted(self.raw_dir.glob("*.csv")):
                parsed = parse_symbol_timeframe_from_name(csv_path)
                if parsed and parsed not in discovered:
                    discovered[parsed] = (csv_path, parsed[0], parsed[1], False)

        return list(discovered.values())

    def ingest_csv(
        self,
        csv_path: Path,
        symbol: str,
        timeframe: str,
        is_readonly_source: bool = False,
        source_type: str = "dukascopy_csv",
        source_timezone: str = "UTC",
        force_rebuild: bool = False,
    ) -> DataQualityReport:
        """Validate a CSV file, save a separate cleaned Parquet dataset, and update SQLite."""
        sym = symbol.strip().upper()
        tf = timeframe.strip().lower()
        dataset_id = f"{sym}_{tf}"
        cleaned_path = self.cleaned_dir / f"{dataset_id}.parquet"

        existing = self.db.get_dataset(dataset_id)
        file_sha = compute_file_sha256(csv_path)
        if (
            not force_rebuild
            and existing
            and existing.get("file_sha256") == file_sha
            and cleaned_path.exists()
        ):
            cached_report = self.db.get_quality_report(dataset_id)
            if cached_report:
                return DataQualityReport(**cached_report)

        raw_df, price_side = load_ohlcv_csv(csv_path, source_timezone=source_timezone)
        report = validate_ohlcv(raw_df, symbol=sym, timeframe=tf, price_side=price_side)
        cleaned_df = clean_ohlcv(raw_df)
        save_cleaned_parquet(cleaned_df, cleaned_path)

        self.db.upsert_dataset(
            {
                "dataset_id": dataset_id,
                "symbol": sym,
                "timeframe": tf,
                "source_type": source_type,
                "raw_path": str(csv_path),
                "cleaned_path": str(cleaned_path),
                "price_side": price_side,
                "row_count": int(len(cleaned_df)),
                "start_utc": report.start_utc,
                "end_utc": report.end_utc,
                "file_sha256": file_sha,
                "quality_status": report.quality_status,
                "is_readonly_source": 1 if is_readonly_source else 0,
            }
        )
        self.db.insert_quality_report(dataset_id, report.to_dict())
        self.db.log_event(
            "INFO",
            "data_manager",
            f"Ingested {dataset_id} ({len(cleaned_df)} rows, status={report.quality_status})",
            {"raw_path": str(csv_path), "cleaned_path": str(cleaned_path)},
        )
        return report

    def sync_all_datasets(self, force_rebuild: bool = False) -> list[DataQualityReport]:
        """Discover, validate, and cache all raw datasets into Parquet + SQLite."""
        reports: list[DataQualityReport] = []
        for path, sym, tf, is_ro in self.discover_raw_files():
            reports.append(
                self.ingest_csv(
                    csv_path=path,
                    symbol=sym,
                    timeframe=tf,
                    is_readonly_source=is_ro,
                    force_rebuild=force_rebuild,
                )
            )
        return reports

    def list_datasets(self) -> list[dict[str, Any]]:
        """Return registered datasets ordered by instrument priority and timeframe."""
        return self.db.list_datasets()

    def load_candles(
        self,
        symbol: str,
        timeframe: str,
        start_utc: str | pd.Timestamp | None = None,
        end_utc: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Load cleaned OHLCV dataset from Parquet with optional date slicing."""
        dataset_id = f"{symbol.strip().upper()}_{timeframe.strip().lower()}"
        rec = self.db.get_dataset(dataset_id)
        if not rec or not rec.get("cleaned_path"):
            raise FileNotFoundError(
                f"Dataset '{dataset_id}' is not indexed/cleaned yet. Run sync_all_datasets() first."
            )
        cleaned_path = Path(rec["cleaned_path"])
        if not cleaned_path.exists():
            raise FileNotFoundError(f"Cleaned Parquet missing: {cleaned_path}")
        return load_cleaned_parquet(cleaned_path, start_utc=start_utc, end_utc=end_utc)
