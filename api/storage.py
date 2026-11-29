"""
Cloud-safe storage and database resolver for FastAPI (local + Vercel Hobby).

- Locally: uses E:\\trade back\\data_store\\research.db and E:\\trade back\\data_store\\cleaned\\
- On Vercel (ephemeral FS): uses /tmp/trade_lab_store so SQLite and Parquet caches
  work without crashing on read-only /var/task.
- Never modifies or assumes local Windows paths (D:\\desktop\\...) in cloud mode.
"""
from __future__ import annotations

import os
from pathlib import Path

from config.settings import DB_PATH, DATA_STORE_DIR
from src.core.database_manager import DatabaseManager
from src.data.data_manager import DataManager


def is_vercel_runtime() -> bool:
    return os.environ.get("VERCEL") == "1" or not os.access(Path(__file__).resolve().parent.parent, os.W_OK)


def get_runtime_db_and_data_mgr() -> tuple[DatabaseManager, DataManager, dict[str, str]]:
    """Return initialized DatabaseManager, DataManager, and storage mode metadata."""
    if is_vercel_runtime():
        tmp_root = Path("/tmp/trade_lab_store")
        cleaned_dir = tmp_root / "cleaned"
        raw_dir = tmp_root / "raw" / "dukascopy"
        readonly_dir = tmp_root / "readonly_empty"
        cleaned_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)
        readonly_dir.mkdir(parents=True, exist_ok=True)
        db = DatabaseManager(db_path=tmp_root / "research.db")
        data_mgr = DataManager(db=db, readonly_dir=readonly_dir, raw_dir=raw_dir, cleaned_dir=cleaned_dir)
        mode = {
            "environment": "vercel_serverless",
            "persistence": "ephemeral_tmp",
            "note": (
                "Vercel Hobby provides ephemeral /tmp storage only. "
                "For permanent database & dataset persistence across cold starts, "
                "connect Turso (free libSQL) and Cloudflare R2 (10 GB free)."
            ),
        }
        return db, data_mgr, mode

    DATA_STORE_DIR.mkdir(parents=True, exist_ok=True)
    db = DatabaseManager(db_path=DB_PATH)
    data_mgr = DataManager(db=db)
    mode = {
        "environment": "local_server",
        "persistence": "local_disk",
        "note": "Using persistent local SQLite (data_store/research.db) and Parquet store.",
    }
    return db, data_mgr, mode
