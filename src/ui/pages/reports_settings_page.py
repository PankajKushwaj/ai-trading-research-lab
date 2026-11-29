from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from config.settings import APP_VERSION, DB_PATH
from src.analytics.report_generator import (
    export_backtest_excel_bytes,
    export_backtest_pdf_bytes,
    export_trades_csv_bytes,
)
from src.core.ai_provider import GeminiProvider
from src.core.database_manager import DatabaseManager
from src.core.instrument_specs import InstrumentRegistry


def render_reports_and_settings(
    db: DatabaseManager,
    registry: InstrumentRegistry,
) -> None:
    """Render Reports & Data Export, Backtest Version Comparison, and Settings."""
    st.title("Reports and Settings")

    tab_exp, tab_cmp, tab_set = st.tabs(
        ["Export Research Reports", "Compare Backtest Versions", "System & Secrets Settings"]
    )

    runs = db.list_backtests()
    with tab_exp:
        if not runs:
            st.info("No saved backtests to export yet. Run a backtest in **Backtesting Workspace** first.")
        else:
            chosen_id = st.selectbox(
                "Select Backtest to Export",
                [r["backtest_id"] for r in runs],
                format_func=lambda bid: next(
                    f"{r['backtest_id']} | {r['symbol']} {r['timeframe'].upper()} | {r['strategy_id']}"
                    for r in runs
                    if r["backtest_id"] == bid
                ),
            )
            run_row = next(r for r in runs if r["backtest_id"] == chosen_id)
            trades = db.get_backtest_trades(chosen_id)

            c1, c2, c3, c4 = st.columns(4)
            c1.download_button(
                "Download Trades (CSV)",
                data=export_trades_csv_bytes(trades),
                file_name=f"{chosen_id}_trades.csv",
                mime="text/csv",
                width="stretch",
            )
            c2.download_button(
                "Download Workbook (Excel)",
                data=export_backtest_excel_bytes(run_row, trades),
                file_name=f"{chosen_id}_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
            c3.download_button(
                "Download Report (PDF)",
                data=export_backtest_pdf_bytes(run_row, trades),
                file_name=f"{chosen_id}_report.pdf",
                mime="application/pdf",
                width="stretch",
            )
            manifest_json = json.dumps(
                {
                    "backtest_id": run_row["backtest_id"],
                    "strategy_id": run_row["strategy_id"],
                    "strategy_version": run_row["strategy_version"],
                    "metrics": json.loads(run_row["metrics_json"]),
                    "execution_assumptions": json.loads(run_row["execution_assumptions_json"]),
                    "backtest_config": json.loads(run_row["backtest_config_json"]),
                },
                indent=2,
            )
            c4.download_button(
                "Download Config & Summary (JSON)",
                data=manifest_json.encode("utf-8"),
                file_name=f"{chosen_id}_manifest.json",
                mime="application/json",
                width="stretch",
            )

    with tab_cmp:
        if not runs:
            st.info("No saved backtests to compare yet.")
        else:
            comp_rows = []
            for r in runs:
                m = json.loads(r["metrics_json"])
                comp_rows.append(
                    {
                        "Backtest ID": r["backtest_id"],
                        "Symbol": r["symbol"],
                        "TF": r["timeframe"].upper(),
                        "Strategy": f"{r['strategy_id']} v{r['strategy_version']}",
                        "Trades": m.get("total_trades"),
                        "Win Rate %": m.get("win_rate_pct"),
                        "Net Profit ($)": m.get("net_profit_usd"),
                        "PF": m.get("profit_factor"),
                        "Max DD %": m.get("max_drawdown_pct"),
                        "Expectancy (R)": m.get("expectancy_r"),
                        "Sharpe": m.get("sharpe_ratio"),
                        "Created (UTC)": r["created_at_utc"],
                    }
                )
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    with tab_set:
        st.subheader("Application & Database Diagnostics")
        st.markdown(f"- **Software Version:** `{APP_VERSION}`")
        st.markdown(f"- **SQLite Database:** `{DB_PATH}`")
        st.markdown(f"- **Broker Profiles:** `{', '.join(registry.list_broker_profiles())}`")
        prov = GeminiProvider()
        st.markdown(
            f"- **Gemini API Status:** {'Configured via environment/.env' if prov.is_configured() else 'Not configured (set GEMINI_API_KEY in E:\\trade back\\.env)'}"
        )
        st.json(db.get_table_counts())
        col_b1, col_b2 = st.columns(2)
        if DB_PATH.exists():
            col_b1.download_button(
                "Download Research Database (research.db)",
                data=DB_PATH.read_bytes(),
                file_name="research_backup.db",
                mime="application/octet-stream",
                width="stretch",
            )
        if col_b2.button("Create Timestamped Full ZIP Backup", type="primary", width="stretch"):
            from scripts.backup_and_restore import create_backup_archive

            zip_path = create_backup_archive()
            st.success(f"Backup created at `{zip_path}`")
