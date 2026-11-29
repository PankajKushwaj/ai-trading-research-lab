from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import APP_VERSION, READONLY_XAUUSD_DATA_DIR, THEME
from src.core.database_manager import DatabaseManager
from src.core.instrument_specs import InstrumentRegistry
from src.data.data_manager import DataManager


def render_overview(
    db: DatabaseManager,
    data_mgr: DataManager,
    registry: InstrumentRegistry,
) -> None:
    """Render Phase 2 Overview dashboard showing live datasets, specs, and system status."""
    st.title("AI Trading Research Lab — Overview")
    st.caption(
        f"Version `{APP_VERSION}` | Read-only legacy data: `{READONLY_XAUUSD_DATA_DIR}` | "
        "All prices Dukascopy BID unless BID/ASK CSV imported."
    )

    datasets = data_mgr.list_datasets()
    counts = db.get_table_counts()
    instruments_present = sorted({d["symbol"] for d in datasets})
    total_candles = sum(int(d["row_count"]) for d in datasets)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed Datasets", f"{len(datasets)}")
    c2.metric("Active Instruments", f"{len(instruments_present)} / {len(registry.list_symbols())}")
    c3.metric("Total Validated Candles", f"{total_candles:,}")
    c4.metric("Saved Backtests", f"{counts.get('backtests', 0)}")

    st.subheader("Instrument Specifications & Broker Profile")
    profiles = registry.list_broker_profiles()
    selected_profile = st.selectbox("Broker Specification Profile", profiles, index=0)

    spec_rows = []
    for sym in registry.list_symbols():
        spec = registry.get(sym, broker_profile=selected_profile)
        ref_price = 2650.0 if sym == "XAUUSD" else (150.0 if sym == "USDJPY" else 1.10)
        pip_val = spec.pip_value_per_lot(price=ref_price)
        spec_rows.append(
            {
                "Priority": spec.priority,
                "Symbol": spec.symbol,
                "Class": spec.asset_class,
                "Contract Size": f"{spec.contract_size:,.0f} {spec.contract_unit}",
                "Pip Size": spec.pip_size,
                "Point / Tick": f"{spec.point_size} / {spec.tick_size}",
                "Pip Val / Lot (USD)": f"${pip_val:,.2f}" + (" (at ref price)" if spec.base_currency == "USD" else ""),
                "Spread (pips)": spec.default_spread_pips,
                "Comm / Lot (USD)": f"${spec.default_commission_per_lot:.2f}",
                "USD Exposure (Long)": spec.usd_side.replace("_", " "),
            }
        )
    st.dataframe(pd.DataFrame(spec_rows), width="stretch", hide_index=True)

    st.subheader("Historical Coverage Summary")
    if not datasets:
        st.info(
            "No datasets indexed in SQLite yet. Open **Historical Data Manager** and click "
            "**Scan & Validate Local Datasets**."
        )
    else:
        summary_rows = [
            {
                "Instrument": d["symbol"],
                "Timeframe": d["timeframe"].upper(),
                "Rows": f"{int(d['row_count']):,}",
                "Start (UTC)": d["start_utc"][:19].replace("T", " "),
                "End (UTC)": d["end_utc"][:19].replace("T", " "),
                "Price Side": d["price_side"],
                "Quality": d["quality_status"],
                "Unexpected Gaps": d.get("unexpected_gaps", 0),
                "Source": "Read-Only Legacy" if d["is_readonly_source"] else "App Data Store",
            }
            for d in datasets
        ]
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    st.markdown(
        f"""
        <div class="terminal-card" style="border-left: 4px solid {THEME['primary_fuchsia']};">
            <strong>Phase 2 Foundation Active</strong><br/>
            Database: <code>{db.db_path}</code><br/>
            Backtesting Engine (Phase 3), Calculators (Phase 4), Strategy Builders (Phase 5),
            Interactive Replay &amp; Correlation (Phase 6), and Prop Firm / AI Analyst / Optimizer (Phase 7)
            will activate sequentially in upcoming phases.
        </div>
        """,
        unsafe_allow_html=True,
    )
