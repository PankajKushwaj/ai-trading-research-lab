from pathlib import Path

from src.core.database_manager import DatabaseManager
from src.data.data_manager import DataManager


def test_data_manager_ingest_and_load_csv(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    cleaned_dir = tmp_path / "cleaned"
    raw_dir.mkdir()
    csv_file = raw_dir / "EURUSD_h1_sample.csv"
    csv_file.write_text(
        "Date,Open,High,Low,Close,Volume\n"
        "2025-01-06 00:00:00,1.0300,1.0320,1.0290,1.0310,100\n"
        "2025-01-06 01:00:00,1.0310,1.0330,1.0305,1.0325,120\n"
        "2025-01-06 02:00:00,1.0325,1.0340,1.0315,1.0330,90\n",
        encoding="utf-8",
    )

    db = DatabaseManager(db_path=tmp_path / "db.sqlite")
    mgr = DataManager(db=db, readonly_dir=tmp_path / "nonexistent", raw_dir=raw_dir, cleaned_dir=cleaned_dir)
    reports = mgr.sync_all_datasets()
    assert len(reports) == 1
    assert reports[0].symbol == "EURUSD"
    assert reports[0].valid_rows == 3
    assert reports[0].quality_status == "CLEAN"

    loaded = mgr.load_candles("EURUSD", "h1", start_utc="2025-01-06 01:00:00")
    assert len(loaded) == 2
    assert float(loaded["close"].iloc[0]) == 1.0325
