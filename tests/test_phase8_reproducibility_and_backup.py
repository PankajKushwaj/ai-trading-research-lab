from pathlib import Path
import sqlite3

import pandas as pd
import pytest

from scripts.backup_and_restore import create_backup_archive, restore_backup_archive
from src.core.database_manager import DatabaseManager
from src.engine.backtest_engine import BacktestEngine
from src.engine.execution_engine import ExecutionConfig
from src.strategy.strategy_engine import get_builtin_presets


def test_backtest_is_100_percent_reproducible():
    ts = pd.date_range("2025-05-01 00:00", periods=100, freq="1h", tz="UTC")
    closes = [2600.0 + (i % 12) * 1.5 - (i % 5) * 0.8 for i in range(100)]
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": closes,
            "high": [c + 2.0 for c in closes],
            "low": [c - 2.0 for c in closes],
            "close": [c + 0.5 for c in closes],
            "volume": [100.0] * 100,
        }
    )
    strat = get_builtin_presets("XAUUSD", "h1")["EMA 20/50 Crossover + ATR Risk"]
    cfg = ExecutionConfig(spread_pips=1.8, commission_per_lot=6.0, use_ltf_resolution=False)

    eng = BacktestEngine()
    r1 = eng.run(df=df, strategy=strat, initial_balance=10_000.0, execution_config=cfg)
    r2 = eng.run(df=df, strategy=strat, initial_balance=10_000.0, execution_config=cfg)

    assert r1.analytics.to_summary_dict() == r2.analytics.to_summary_dict()
    assert [(t.entry_time_utc, t.exit_time_utc, t.net_pnl_usd) for t in r1.trades] == [
        (t.entry_time_utc, t.exit_time_utc, t.net_pnl_usd) for t in r2.trades
    ]


def test_backup_and_restore_roundtrip(tmp_path: Path):
    db_file = tmp_path / "data_store" / "research.db"
    cfg_dir = tmp_path / "config"
    strat_dir = tmp_path / "strategies"
    backups_dir = tmp_path / "backups"
    cfg_dir.mkdir(parents=True)
    strat_dir.mkdir(parents=True)
    (cfg_dir / "instruments.json").write_text('{"test": 1}', encoding="utf-8")
    (strat_dir / "my_strat.json").write_text('{"name": "s1"}', encoding="utf-8")

    db = DatabaseManager(db_path=db_file)
    db.log_event("INFO", "test", "backup roundtrip check")

    arc = create_backup_archive(
        db_path=db_file,
        config_dir=cfg_dir,
        strategies_dir=strat_dir,
        backups_dir=backups_dir,
    )
    assert arc.exists()

    restore_target = tmp_path / "restored"
    restored = restore_backup_archive(arc, target_root=restore_target)
    assert "data_store/research.db" in restored
    assert "config/instruments.json" in restored
    assert "strategies/my_strat.json" in restored

    conn = sqlite3.connect(restore_target / "data_store" / "research.db")
    cnt = conn.execute("SELECT COUNT(*) FROM app_logs").fetchone()[0]
    conn.close()
    assert cnt == 1
