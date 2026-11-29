from pathlib import Path

from src.core.database_manager import DatabaseManager


def test_database_roundtrip(tmp_path: Path):
    db = DatabaseManager(db_path=tmp_path / "test_research.db")
    db.upsert_dataset(
        {
            "dataset_id": "XAUUSD_h1",
            "symbol": "XAUUSD",
            "timeframe": "h1",
            "source_type": "dukascopy_csv",
            "raw_path": r"D:\desktop\BACKTESTING\duka\data\XAUUSD_h1_20161019_20261020.csv",
            "cleaned_path": str(tmp_path / "XAUUSD_h1.parquet"),
            "price_side": "BID",
            "row_count": 59124,
            "start_utc": "2016-10-19T07:00:00+00:00",
            "end_utc": "2026-10-19T16:00:00+00:00",
            "file_sha256": "abc123",
            "quality_status": "CLEAN",
            "is_readonly_source": 1,
        }
    )
    rec = db.get_dataset("XAUUSD_h1")
    assert rec is not None
    assert rec["symbol"] == "XAUUSD"
    assert rec["row_count"] == 59124
    assert db.get_table_counts()["datasets"] == 1
