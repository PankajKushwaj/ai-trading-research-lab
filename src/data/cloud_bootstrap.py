from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from src.data.data_loader import DukascopyFetcher, compute_file_sha256, load_cleaned_parquet
from src.data.data_manager import DataManager, parse_symbol_timeframe_from_name
from src.data.data_validator import validate_ohlcv

log = logging.getLogger(__name__)

STARTER_DATASETS: tuple[tuple[str, str], ...] = (
    ("XAUUSD", "h1"),
    ("XAUUSD", "d1"),
    ("EURUSD", "h1"),
    ("EURUSD", "d1"),
)


def index_existing_parquets(data_mgr: DataManager) -> int:
    """Index any existing cleaned Parquet files into SQLite if missing from db."""
    existing_ids = {d["dataset_id"] for d in data_mgr.list_datasets()}
    indexed = 0
    for pq_path in sorted(data_mgr.cleaned_dir.glob("*.parquet")):
        parsed = parse_symbol_timeframe_from_name(pq_path)
        if not parsed:
            continue
        sym, tf = parsed
        dataset_id = f"{sym}_{tf}"
        if dataset_id in existing_ids:
            continue
        try:
            df = load_cleaned_parquet(pq_path)
            if df.empty:
                continue
            report = validate_ohlcv(df, symbol=sym, timeframe=tf)
            data_mgr.db.upsert_dataset(
                {
                    "dataset_id": dataset_id,
                    "symbol": sym,
                    "timeframe": tf,
                    "source_type": "cleaned_parquet",
                    "price_side": "BID",
                    "raw_path": str(pq_path),
                    "cleaned_path": str(pq_path),
                    "row_count": len(df),
                    "start_utc": df["timestamp"].iloc[0].isoformat(),
                    "end_utc": df["timestamp"].iloc[-1].isoformat(),
                    "file_sha256": compute_file_sha256(pq_path),
                    "quality_status": report.quality_status,
                    "is_readonly_source": False,
                }
            )
            data_mgr.db.insert_quality_report(dataset_id, report.to_dict())
            indexed += 1
        except Exception as exc:
            log.warning("Failed to index %s: %s", pq_path.name, exc)
    return indexed


def bootstrap_datasets_if_empty(data_mgr: DataManager, start_date: str = "2024-01-01") -> int:
    """Ensure starter datasets exist on ephemeral cloud deployments (once per empty store)."""
    if data_mgr.list_datasets():
        return 0

    indexed = index_existing_parquets(data_mgr)
    if indexed > 0 or data_mgr.list_datasets():
        return indexed

    if os.environ.get("PYTEST_CURRENT_TEST"):
        return 0

    fetcher = DukascopyFetcher()
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    loaded = 0
    for sym, tf in STARTER_DATASETS:
        try:
            out_csv = fetcher.download(
                symbol=sym,
                timeframe=tf,
                start_date=start_date,
                end_date=today_str,
                skip_if_exists=True,
            )
            data_mgr.ingest_csv(
                csv_path=out_csv,
                symbol=sym,
                timeframe=tf,
                is_readonly_source=False,
                force_rebuild=False,
            )
            loaded += 1
        except Exception as exc:
            log.warning("Cloud starter fetch skipped for %s %s: %s", sym, tf, exc)
    return loaded
