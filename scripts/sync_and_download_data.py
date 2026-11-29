"""Sync existing read-only XAUUSD datasets and download/validate priority FX datasets."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import ensure_app_directories
from src.core.database_manager import DatabaseManager
from src.data.data_loader import DukascopyFetcher
from src.data.data_manager import DataManager

FX_PRIORITY_SYMBOLS = [
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USDCHF",
    "USDCAD",
    "AUDUSD",
    "NZDUSD",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync XAUUSD and download FX datasets.")
    parser.add_argument(
        "--timeframes",
        nargs="+",
        default=["d1", "h1"],
        help="Timeframes to download for FX pairs (default: d1 h1).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=FX_PRIORITY_SYMBOLS,
        help="FX symbols to download (default: all 7 priority USD pairs).",
    )
    parser.add_argument("--start", default="2003-01-01", help="Start date YYYY-MM-DD (UTC).")
    parser.add_argument("--skip-sync-xau", action="store_true", help="Skip syncing existing local CSVs.")
    args = parser.parse_args()

    ensure_app_directories()
    db = DatabaseManager()
    mgr = DataManager(db=db)
    fetcher = DukascopyFetcher()

    if not args.skip_sync_xau:
        print("=== Syncing & validating existing local datasets (read-only XAUUSD + raw) ===")
        reports = mgr.sync_all_datasets(force_rebuild=False)
        for rep in reports:
            print(
                f"  {rep.symbol} {rep.timeframe.upper():<3} | rows={rep.valid_rows:,} | "
                f"{rep.start_utc[:10]} -> {rep.end_utc[:10]} | status={rep.quality_status}"
            )

    print(f"\n=== Downloading FX pairs ({', '.join(args.symbols)}) for {', '.join(args.timeframes)} ===")
    for tf in args.timeframes:
        for sym in args.symbols:
            try:
                csv_path = fetcher.download(
                    symbol=sym,
                    timeframe=tf,
                    start_date=args.start,
                    skip_if_exists=True,
                    progress_cb=lambda msg: print(f"  {msg}", flush=True),
                )
                rep = mgr.ingest_csv(
                    csv_path=csv_path,
                    symbol=sym,
                    timeframe=tf,
                    is_readonly_source=False,
                )
                print(
                    f"  VALIDATED {rep.symbol} {rep.timeframe.upper()}: {rep.valid_rows:,} rows "
                    f"({rep.start_utc[:10]} -> {rep.end_utc[:10]}) | status={rep.quality_status} | "
                    f"unexpected_gaps={rep.unexpected_gaps}",
                    flush=True,
                )
            except Exception as exc:
                print(f"  ERROR {sym} {tf.upper()}: {exc}", flush=True)


if __name__ == "__main__":
    main()
