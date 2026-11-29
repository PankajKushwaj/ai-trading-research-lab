from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.core.database_manager import DatabaseManager


def render_trade_history(db: DatabaseManager) -> None:
    """Render auditable trade-by-trade history for all saved backtests."""
    st.title("Trade History")

    runs = db.list_backtests()
    if not runs:
        st.info("No saved backtests found. Run a backtest in **Backtesting Workspace** first.")
        return

    labels = {
        r["backtest_id"]: (
            f"{r['backtest_id']} | {r['symbol']} {r['timeframe'].upper()} | "
            f"{r['strategy_id']} | Net=${json.loads(r['metrics_json']).get('net_profit_usd', 0):,.2f} | "
            f"Trades={json.loads(r['metrics_json']).get('total_trades', 0)} | {r['created_at_utc']}"
        )
        for r in runs
    }
    selected_id = st.selectbox("Select Saved Backtest", list(labels.keys()), format_func=lambda k: labels[k])
    run = next(r for r in runs if r["backtest_id"] == selected_id)
    trades = db.get_backtest_trades(selected_id)

    metrics = json.loads(run["metrics_json"])
    assumptions = json.loads(run["execution_assumptions_json"])
    st.caption(
        f"Dataset: `{run['dataset_id']}` ({run['dataset_start_utc'][:10]} → {run['dataset_end_utc'][:10]}) | "
        f"Spread={assumptions.get('spread_pips')} pips | Comm=${assumptions.get('commission_per_lot')}/lot | "
        f"Ambiguous={assumptions.get('ambiguous_bar_policy')} | LTF={assumptions.get('ltf_timeframe') or 'None'}"
    )

    if not trades:
        st.warning("This backtest recorded 0 trades.")
        return

    df_t = pd.DataFrame(trades)
    f1, f2, f3 = st.columns(3)
    dir_filter = f1.multiselect("Direction", sorted(df_t["direction"].unique()), default=sorted(df_t["direction"].unique()))
    sess_filter = f2.multiselect("Session", sorted(df_t["session_name"].fillna("Unknown").unique()), default=sorted(df_t["session_name"].fillna("Unknown").unique()))
    outcome_filter = f3.selectbox("Outcome", ["All", "Winners (>0)", "Losers (<0)"])

    mask = df_t["direction"].isin(dir_filter) & df_t["session_name"].fillna("Unknown").isin(sess_filter)
    if outcome_filter == "Winners (>0)":
        mask &= df_t["net_pnl_usd"] > 0
    elif outcome_filter == "Losers (<0)":
        mask &= df_t["net_pnl_usd"] < 0
    filtered = df_t.loc[mask].copy()

    st.metric("Filtered Trades / Net P&L", f"{len(filtered)} / ${filtered['net_pnl_usd'].sum():,.2f}")
    st.dataframe(filtered, width="stretch", hide_index=True)

    st.download_button(
        label="Export Filtered Trades (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name=f"{selected_id}_trades.csv",
        mime="text/csv",
    )

    with st.expander("Recorded Metrics & Audit Configuration"):
        st.json({"metrics": metrics, "execution_assumptions": assumptions})
