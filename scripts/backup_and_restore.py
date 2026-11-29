"""Backup and recovery utilities for SQLite database, configs, and strategies."""
from __future__ import annotations

import argparse
import shutil
import sqlite3
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import CONFIG_DIR, DB_PATH, PROJECT_ROOT, STRATEGIES_DIR

BACKUPS_DIR = PROJECT_ROOT / "backups"


def create_backup_archive(
    db_path: Path | None = None,
    config_dir: Path | None = None,
    strategies_dir: Path | None = None,
    backups_dir: Path | None = None,
) -> Path:
    """Create a consistent timestamped ZIP backup using SQLite online backup API."""
    src_db = Path(db_path or DB_PATH)
    src_cfg = Path(config_dir or CONFIG_DIR)
    src_strats = Path(strategies_dir or STRATEGIES_DIR)
    out_dir = Path(backups_dir or BACKUPS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    zip_path = out_dir / f"research_lab_backup_{stamp}.zip"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        if src_db.exists():
            snap_db = tmp / "research.db"
            src_conn = sqlite3.connect(src_db)
            dst_conn = sqlite3.connect(snap_db)
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
                src_conn.close()

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if (tmp / "research.db").exists():
                zf.write(tmp / "research.db", arcname="data_store/research.db")
            if src_cfg.exists():
                for f in src_cfg.rglob("*"):
                    if f.is_file() and "__pycache__" not in f.parts:
                        zf.write(f, arcname=f"config/{f.relative_to(src_cfg)}")
            if src_strats.exists():
                for f in src_strats.rglob("*"):
                    if f.is_file():
                        zf.write(f, arcname=f"strategies/{f.relative_to(src_strats)}")

    return zip_path


def restore_backup_archive(
    archive_path: Path,
    target_root: Path | None = None,
) -> list[str]:
    """Restore a backup archive safely to target_root (defaults to PROJECT_ROOT)."""
    arc = Path(archive_path)
    if not arc.exists():
        raise FileNotFoundError(f"Backup archive not found: {arc}")
    dest = Path(target_root or PROJECT_ROOT)
    restored: list[str] = []
    with zipfile.ZipFile(arc, "r") as zf:
        for member in zf.namelist():
            member_path = Path(member)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe archive path detected: {member}")
            zf.extract(member, path=dest)
            restored.append(member)
    return restored


def main() -> None:
    parser = argparse.ArgumentParser(description="Backup or restore AI Trading Research Lab.")
    parser.add_argument("action", choices=["backup", "restore"], help="Action to perform.")
    parser.add_argument("--archive", help="Path to backup ZIP (required for restore).")
    args = parser.parse_args()

    if args.action == "backup":
        out = create_backup_archive()
        print(f"Created backup: {out}")
    else:
        if not args.archive:
            raise SystemExit("--archive is required for restore.")
        files = restore_backup_archive(Path(args.archive))
        print(f"Restored {len(files)} files from {args.archive}.")


if __name__ == "__main__":
    main()
