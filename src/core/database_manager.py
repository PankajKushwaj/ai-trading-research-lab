from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config.settings import DB_PATH


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    source_type TEXT NOT NULL,
    raw_path TEXT NOT NULL,
    cleaned_path TEXT,
    price_side TEXT NOT NULL DEFAULT 'BID',
    row_count INTEGER NOT NULL,
    start_utc TEXT NOT NULL,
    end_utc TEXT NOT NULL,
    file_sha256 TEXT,
    quality_status TEXT NOT NULL,
    is_readonly_source INTEGER NOT NULL DEFAULT 0,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS data_quality_reports (
    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT NOT NULL,
    checked_at_utc TEXT NOT NULL,
    total_rows INTEGER NOT NULL,
    invalid_rows INTEGER NOT NULL,
    duplicate_timestamps INTEGER NOT NULL,
    out_of_order_rows INTEGER NOT NULL,
    invalid_ohlc_rows INTEGER NOT NULL,
    zero_volume_rows INTEGER NOT NULL,
    negative_volume_rows INTEGER NOT NULL,
    sunday_partial_bars INTEGER NOT NULL,
    expected_rollover_gaps INTEGER NOT NULL,
    unexpected_gaps INTEGER NOT NULL,
    max_gap_minutes REAL NOT NULL,
    max_gap_timestamp_utc TEXT,
    warnings_json TEXT NOT NULL,
    report_json TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS broker_profiles (
    profile_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT,
    config_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS strategies (
    strategy_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    creation_method TEXT NOT NULL,
    description TEXT,
    current_version INTEGER NOT NULL DEFAULT 1,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS strategy_versions (
    version_id TEXT PRIMARY KEY,
    strategy_id TEXT NOT NULL,
    version_number INTEGER NOT NULL,
    spec_json TEXT NOT NULL,
    python_code TEXT,
    notes TEXT,
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY (strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS backtests (
    backtest_id TEXT PRIMARY KEY,
    strategy_id TEXT,
    strategy_version INTEGER,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    dataset_start_utc TEXT NOT NULL,
    dataset_end_utc TEXT NOT NULL,
    instrument_spec_json TEXT NOT NULL,
    execution_assumptions_json TEXT NOT NULL,
    backtest_config_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    software_version TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    backtest_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_time_utc TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_time_utc TEXT NOT NULL,
    exit_price REAL NOT NULL,
    position_size_lots REAL NOT NULL,
    stop_loss REAL,
    take_profit REAL,
    initial_risk_usd REAL NOT NULL,
    gross_pnl_usd REAL NOT NULL DEFAULT 0.0,
    net_pnl_usd REAL NOT NULL,
    r_multiple REAL,
    trading_costs_usd REAL NOT NULL,
    spread_cost_usd REAL NOT NULL DEFAULT 0.0,
    commission_usd REAL NOT NULL DEFAULT 0.0,
    slippage_cost_usd REAL NOT NULL DEFAULT 0.0,
    entry_reason TEXT,
    exit_reason TEXT,
    resolution_method TEXT DEFAULT 'single_bar',
    duration_bars INTEGER DEFAULT 1,
    session_name TEXT DEFAULT 'Unknown',
    FOREIGN KEY (backtest_id) REFERENCES backtests(backtest_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS prop_firm_profiles (
    profile_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    config_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at_utc TEXT NOT NULL,
    level TEXT NOT NULL,
    module TEXT NOT NULL,
    message TEXT NOT NULL,
    details_json TEXT
);

CREATE TABLE IF NOT EXISTS position_drawings (
    drawing_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_ts INTEGER NOT NULL,
    end_ts INTEGER NOT NULL,
    drawing_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseManager:
    """SQLite persistence layer for datasets, quality reports, strategies, and backtests."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path or DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(trades)").fetchall()
            }
            migrations = {
                "gross_pnl_usd": "REAL NOT NULL DEFAULT 0.0",
                "spread_cost_usd": "REAL NOT NULL DEFAULT 0.0",
                "commission_usd": "REAL NOT NULL DEFAULT 0.0",
                "slippage_cost_usd": "REAL NOT NULL DEFAULT 0.0",
                "resolution_method": "TEXT DEFAULT 'single_bar'",
                "duration_bars": "INTEGER DEFAULT 1",
                "session_name": "TEXT DEFAULT 'Unknown'",
            }
            for col, ddl in migrations.items():
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE trades ADD COLUMN {col} {ddl};")

    def upsert_dataset(self, record: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    dataset_id, symbol, timeframe, source_type, raw_path, cleaned_path,
                    price_side, row_count, start_utc, end_utc, file_sha256,
                    quality_status, is_readonly_source, updated_at_utc
                ) VALUES (
                    :dataset_id, :symbol, :timeframe, :source_type, :raw_path, :cleaned_path,
                    :price_side, :row_count, :start_utc, :end_utc, :file_sha256,
                    :quality_status, :is_readonly_source, :updated_at_utc
                )
                ON CONFLICT(dataset_id) DO UPDATE SET
                    cleaned_path = excluded.cleaned_path,
                    price_side = excluded.price_side,
                    row_count = excluded.row_count,
                    start_utc = excluded.start_utc,
                    end_utc = excluded.end_utc,
                    file_sha256 = excluded.file_sha256,
                    quality_status = excluded.quality_status,
                    updated_at_utc = excluded.updated_at_utc
                """,
                {**record, "updated_at_utc": record.get("updated_at_utc") or utc_now_iso()},
            )

    def insert_quality_report(self, dataset_id: str, report: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM data_quality_reports WHERE dataset_id = ?",
                (dataset_id,),
            )
            conn.execute(
                """
                INSERT INTO data_quality_reports (
                    dataset_id, checked_at_utc, total_rows, invalid_rows,
                    duplicate_timestamps, out_of_order_rows, invalid_ohlc_rows,
                    zero_volume_rows, negative_volume_rows, sunday_partial_bars,
                    expected_rollover_gaps, unexpected_gaps, max_gap_minutes,
                    max_gap_timestamp_utc, warnings_json, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    report.get("checked_at_utc", utc_now_iso()),
                    report["total_rows"],
                    report["invalid_rows"],
                    report["duplicate_timestamps"],
                    report["out_of_order_rows"],
                    report["invalid_ohlc_rows"],
                    report["zero_volume_rows"],
                    report["negative_volume_rows"],
                    report["sunday_partial_bars"],
                    report["expected_rollover_gaps"],
                    report["unexpected_gaps"],
                    report["max_gap_minutes"],
                    report.get("max_gap_timestamp_utc"),
                    json.dumps(report.get("warnings", [])),
                    json.dumps(report),
                ),
            )

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT d.*, q.invalid_rows, q.duplicate_timestamps, q.out_of_order_rows,
                       q.invalid_ohlc_rows, q.sunday_partial_bars, q.expected_rollover_gaps,
                       q.unexpected_gaps, q.max_gap_minutes, q.warnings_json
                FROM datasets d
                LEFT JOIN data_quality_reports q ON d.dataset_id = q.dataset_id
                ORDER BY
                    CASE d.symbol
                        WHEN 'XAUUSD' THEN 1
                        WHEN 'EURUSD' THEN 2
                        WHEN 'GBPUSD' THEN 3
                        WHEN 'USDJPY' THEN 4
                        WHEN 'USDCHF' THEN 5
                        WHEN 'USDCAD' THEN 6
                        WHEN 'AUDUSD' THEN 7
                        WHEN 'NZDUSD' THEN 8
                        ELSE 99
                    END,
                    CASE d.timeframe
                        WHEN 'd1' THEN 1
                        WHEN 'h4' THEN 2
                        WHEN 'h1' THEN 3
                        WHEN 'm30' THEN 4
                        WHEN 'm15' THEN 5
                        WHEN 'm5' THEN 6
                        WHEN 'm1' THEN 7
                        ELSE 99
                    END
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM datasets WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_quality_report(self, dataset_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM data_quality_reports WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row["report_json"])

    def log_event(
        self,
        level: str,
        module: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_logs (logged_at_utc, level, module, message, details_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    utc_now_iso(),
                    level.upper(),
                    module,
                    message,
                    json.dumps(details) if details else None,
                ),
            )

    def save_backtest_result(self, result: Any) -> None:
        """Persist reproducible backtest manifest, metrics, and trade records."""
        m = result.manifest
        summary = result.analytics.to_summary_dict()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO backtests (
                    backtest_id, strategy_id, strategy_version, symbol, timeframe,
                    dataset_id, dataset_start_utc, dataset_end_utc,
                    instrument_spec_json, execution_assumptions_json,
                    backtest_config_json, metrics_json, software_version, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.backtest_id,
                    result.strategy.strategy_id,
                    result.strategy.version,
                    result.instrument_spec.symbol,
                    result.strategy.timeframe,
                    result.dataset_id,
                    result.dataset_start_utc,
                    result.dataset_end_utc,
                    json.dumps(m["instrument_spec"]),
                    json.dumps(m["execution_assumptions"]),
                    json.dumps(m["backtest_config"]),
                    json.dumps(summary),
                    m["software_version"],
                    utc_now_iso(),
                ),
            )
            for t in result.trades:
                conn.execute(
                    """
                    INSERT INTO trades (
                        trade_id, backtest_id, symbol, timeframe, direction,
                        entry_time_utc, entry_price, exit_time_utc, exit_price,
                        position_size_lots, stop_loss, take_profit,
                        initial_risk_usd, gross_pnl_usd, net_pnl_usd, r_multiple,
                        trading_costs_usd, spread_cost_usd, commission_usd,
                        slippage_cost_usd, entry_reason, exit_reason,
                        resolution_method, duration_bars, session_name
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{result.backtest_id}_{t.trade_id}",
                        result.backtest_id,
                        t.symbol,
                        t.timeframe,
                        t.direction,
                        t.entry_time_utc,
                        t.entry_price,
                        t.exit_time_utc,
                        t.exit_price,
                        t.position_size_lots,
                        t.stop_loss,
                        t.take_profit,
                        t.initial_risk_usd,
                        t.gross_pnl_usd,
                        t.net_pnl_usd,
                        t.r_multiple,
                        t.trading_costs_usd,
                        t.spread_cost_usd,
                        t.commission_usd,
                        t.slippage_cost_usd,
                        t.entry_reason,
                        t.exit_reason,
                        t.resolution_method,
                        t.duration_bars,
                        t.session_name,
                    ),
                )

    def list_backtests(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM backtests ORDER BY created_at_utc DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_backtest_trades(self, backtest_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trades WHERE backtest_id = ? ORDER BY entry_time_utc ASC",
                (backtest_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_strategy(self, spec: Any, notes: str = "") -> int:
        """Save or create a new version of a StrategySpec in SQLite. Returns saved version."""
        now = utc_now_iso()
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT current_version FROM strategies WHERE strategy_id = ?",
                (spec.strategy_id,),
            ).fetchone()
            if existing is None:
                version = max(1, int(spec.version))
                conn.execute(
                    """
                    INSERT INTO strategies (
                        strategy_id, name, creation_method, description,
                        current_version, created_at_utc, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        spec.strategy_id,
                        spec.name,
                        spec.creation_method,
                        spec.description,
                        version,
                        now,
                        now,
                    ),
                )
            else:
                version = int(existing["current_version"]) + 1
                conn.execute(
                    """
                    UPDATE strategies
                    SET name = ?, description = ?, current_version = ?, updated_at_utc = ?
                    WHERE strategy_id = ?
                    """,
                    (spec.name, spec.description, version, now, spec.strategy_id),
                )

            spec_dict = spec.to_dict()
            spec_dict["version"] = version
            conn.execute(
                """
                INSERT INTO strategy_versions (
                    version_id, strategy_id, version_number, spec_json,
                    python_code, notes, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"{spec.strategy_id}_v{version}",
                    spec.strategy_id,
                    version,
                    json.dumps(spec_dict),
                    spec.python_code,
                    notes,
                    now,
                ),
            )
        return version

    def list_strategies(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM strategies ORDER BY updated_at_utc DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_strategy_versions(self, strategy_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM strategy_versions WHERE strategy_id = ? ORDER BY version_number DESC",
                (strategy_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def load_strategy_spec_dict(self, strategy_id: str, version: int | None = None) -> dict[str, Any] | None:
        with self.connect() as conn:
            if version is None:
                row = conn.execute(
                    "SELECT spec_json FROM strategy_versions WHERE strategy_id = ? ORDER BY version_number DESC LIMIT 1",
                    (strategy_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT spec_json FROM strategy_versions WHERE strategy_id = ? AND version_number = ?",
                    (strategy_id, version),
                ).fetchone()
        return json.loads(row["spec_json"]) if row else None

    def save_prop_profile(self, profile_id: str, name: str, config_dict: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO prop_firm_profiles (profile_id, name, config_json, created_at_utc, updated_at_utc)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    config_json = excluded.config_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (profile_id, name, json.dumps(config_dict), now, now),
            )

    def list_prop_profiles(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM prop_firm_profiles ORDER BY updated_at_utc DESC").fetchall()
        return [dict(r) for r in rows]

    def save_position_drawing(self, drawing: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO position_drawings (
                    drawing_id, symbol, direction, entry_ts, end_ts, drawing_json, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(drawing_id) DO UPDATE SET
                    symbol = excluded.symbol,
                    direction = excluded.direction,
                    entry_ts = excluded.entry_ts,
                    end_ts = excluded.end_ts,
                    drawing_json = excluded.drawing_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    str(drawing["drawing_id"]),
                    str(drawing["symbol"]).upper(),
                    str(drawing["direction"]).lower(),
                    int(drawing["entry_ts"]),
                    int(drawing["end_ts"]),
                    json.dumps(drawing),
                    now,
                ),
            )

    def list_position_drawings(self, symbol: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if symbol:
                rows = conn.execute(
                    "SELECT drawing_json FROM position_drawings WHERE symbol = ? ORDER BY updated_at_utc DESC",
                    (symbol.strip().upper(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT drawing_json FROM position_drawings ORDER BY updated_at_utc DESC"
                ).fetchall()
        return [json.loads(r["drawing_json"]) for r in rows]

    def delete_position_drawing(self, drawing_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM position_drawings WHERE drawing_id = ?", (drawing_id,))

    def get_table_counts(self) -> dict[str, int]:
        tables = (
            "datasets",
            "data_quality_reports",
            "broker_profiles",
            "strategies",
            "backtests",
            "trades",
            "prop_firm_profiles",
        )
        counts: dict[str, int] = {}
        with self.connect() as conn:
            for tbl in tables:
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        return counts
