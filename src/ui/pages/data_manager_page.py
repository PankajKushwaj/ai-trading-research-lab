from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import (
    DEFAULT_EXECUTION_ASSUMPTIONS,
    RAW_DUKA_DATA_DIR,
    SUPPORTED_INSTRUMENTS,
    SUPPORTED_TIMEFRAMES,
    THEME,
)
from src.data.data_loader import DukascopyFetcher
from src.data.data_manager import DataManager
from src.data.timeframe_manager import compute_previous_period_levels, tag_trading_sessions


def render_data_manager(data_mgr: DataManager) -> None:
    """Render the Historical Data Manager page."""
    st.title("Historical Data Manager")
    st.warning(DEFAULT_EXECUTION_ASSUMPTIONS["bid_only_disclosure"])

    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("Scan & Validate Local Datasets", type="primary", width="stretch"):
            with st.spinner("Scanning, validating, and caching Parquet datasets..."):
                reports = data_mgr.sync_all_datasets(force_rebuild=False)
            st.success(f"Validated and indexed {len(reports)} datasets.")

    with col_b:
        if st.button("Force Full Re-Validation", type="secondary", width="stretch"):
            with st.spinner("Re-validating all raw CSVs and rebuilding Parquet caches..."):
                reports = data_mgr.sync_all_datasets(force_rebuild=True)
            st.success(f"Rebuilt {len(reports)} datasets.")

    datasets = data_mgr.list_datasets()
    if datasets:
        st.subheader("Available Datasets & Quality Status")
        df_view = pd.DataFrame(
            [
                {
                    "Dataset": d["dataset_id"],
                    "Symbol": d["symbol"],
                    "TF": d["timeframe"].upper(),
                    "Candles": int(d["row_count"]),
                    "Start (UTC)": d["start_utc"][:19].replace("T", " "),
                    "End (UTC)": d["end_utc"][:19].replace("T", " "),
                    "Side": d["price_side"],
                    "Status": d["quality_status"],
                    "Invalid": d.get("invalid_rows", 0),
                    "Dups": d.get("duplicate_timestamps", 0),
                    "Bad OHLC": d.get("invalid_ohlc_rows", 0),
                    "Sunday D1": d.get("sunday_partial_bars", 0),
                    "Rollover Gaps": d.get("expected_rollover_gaps", 0),
                    "Unexpected Gaps": d.get("unexpected_gaps", 0),
                }
                for d in datasets
            ]
        )
        st.dataframe(df_view, width="stretch", hide_index=True)

        st.subheader("Inspect Dataset, Sessions & Quality Warnings")
        ds_ids = [d["dataset_id"] for d in datasets]
        chosen_id = st.selectbox("Select Dataset to Inspect", ds_ids)
        chosen = next(d for d in datasets if d["dataset_id"] == chosen_id)

        warnings_list = json.loads(chosen.get("warnings_json") or "[]")
        for w in warnings_list:
            st.info(w)

        c1, c2 = st.columns(2)
        start_slice = c1.text_input("Preview Start (UTC YYYY-MM-DD)", value=chosen["end_utc"][:10])
        # Show last 30 days or up to 500 bars cleanly without overloading RAM
        if st.button("Load Preview Candles", type="primary"):
            df_candles = data_mgr.load_candles(
                chosen["symbol"],
                chosen["timeframe"],
                start_utc=start_slice or None,
            ).tail(300)

            if df_candles.empty:
                st.warning("No candles in the selected preview range.")
            else:
                sess = tag_trading_sessions(df_candles["timestamp"])
                levels = compute_previous_period_levels(df_candles, rollover="ny_close")
                df_candles["Session"] = sess["primary_session"].values
                df_candles["PDH"] = levels["pdh"].values
                df_candles["PDL"] = levels["pdl"].values

                fig = go.Figure(
                    data=[
                        go.Candlestick(
                            x=df_candles["timestamp"],
                            open=df_candles["open"],
                            high=df_candles["high"],
                            low=df_candles["low"],
                            close=df_candles["close"],
                            increasing_line_color=THEME["profit_green"],
                            decreasing_line_color=THEME["loss_red"],
                            name=chosen_id,
                        )
                    ]
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor=THEME["dark_grey"],
                    plot_bgcolor=THEME["dark_grey"],
                    xaxis_rangeslider_visible=False,
                    height=420,
                    title=f"{chosen['symbol']} {chosen['timeframe'].upper()} (Last {len(df_candles)} bars)",
                )
                st.plotly_chart(fig, width="stretch")
                st.dataframe(df_candles.tail(25), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Download Dukascopy Dataset or Import Standard OHLCV CSV")
    tab_dl, tab_csv = st.tabs(["Dukascopy Download", "Import Custom OHLCV CSV"])

    with tab_dl:
        dc1, dc2, dc3, dc4 = st.columns(4)
        dl_sym = dc1.selectbox("Instrument", SUPPORTED_INSTRUMENTS, index=1)
        dl_tf = dc2.selectbox("Timeframe", SUPPORTED_TIMEFRAMES, index=4)
        dl_start = dc3.text_input("Start Date (UTC)", value="2016-01-01")
        dl_end = dc4.text_input("End Date (UTC, optional)", value="")
        if st.button("Download from Dukascopy & Validate", type="primary"):
            fetcher = DukascopyFetcher()
            status_box = st.empty()
            try:
                out_csv = fetcher.download(
                    symbol=dl_sym,
                    timeframe=dl_tf,
                    start_date=dl_start,
                    end_date=dl_end or None,
                    skip_if_exists=False,
                    progress_cb=lambda msg: status_box.text(msg),
                )
                report = data_mgr.ingest_csv(
                    csv_path=out_csv,
                    symbol=dl_sym,
                    timeframe=dl_tf,
                    is_readonly_source=False,
                    force_rebuild=True,
                )
                st.success(f"Downloaded & validated {dl_sym} {dl_tf.upper()}: {report.valid_rows:,} rows ({report.quality_status}).")
            except Exception as exc:
                st.error(f"Download failed: {exc}")

    with tab_csv:
        uc1, uc2, uc3 = st.columns(3)
        up_sym = uc1.selectbox("CSV Symbol", SUPPORTED_INSTRUMENTS, key="up_sym")
        up_tf = uc2.selectbox("CSV Timeframe", SUPPORTED_TIMEFRAMES, key="up_tf")
        up_tz = uc3.text_input("Source Timezone", value="UTC")
        uploaded = st.file_uploader("Upload OHLCV CSV", type=["csv"])
        if uploaded is not None and st.button("Import & Validate CSV", type="primary"):
            target_path = RAW_DUKA_DATA_DIR / f"{up_sym}_{up_tf}_imported_{uploaded.name}"
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = Path(tmp.name)
            target_path.write_bytes(tmp_path.read_bytes())
            tmp_path.unlink(missing_ok=True)
            report = data_mgr.ingest_csv(
                csv_path=target_path,
                symbol=up_sym,
                timeframe=up_tf,
                is_readonly_source=False,
                source_type="custom_csv",
                source_timezone=up_tz,
                force_rebuild=True,
            )
            st.success(f"Imported {up_sym} {up_tf.upper()}: {report.valid_rows:,} rows ({report.quality_status}).")
