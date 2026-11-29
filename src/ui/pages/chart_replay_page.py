from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import TIMEFRAME_MINUTES
from src.core.database_manager import DatabaseManager
from src.core.instrument_specs import InstrumentRegistry
from src.data.data_manager import DataManager
from src.ui.components.tv_chart_replay import render_tv_chart_replay


def _get_price_decimals(symbol: str) -> int:
    try:
        return int(InstrumentRegistry().get(symbol).price_decimals)
    except KeyError:
        return 5


def _load_window_with_warmup(
    data_mgr: DataManager,
    sym: str,
    tf: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    max_bars: int,
    warmup_count: int = 85,
) -> tuple[pd.DataFrame, int, int]:
    """Load target window plus preceding warm-up candles so SMA 20/80 are valid from bar 0."""
    s_utc = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
    e_utc = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    tf_mins = TIMEFRAME_MINUTES[tf]
    lookback = max(pd.Timedelta(minutes=tf_mins * 140), pd.Timedelta(days=4))
    df_all = data_mgr.load_candles(
        sym,
        tf,
        start_utc=(s_utc - lookback).isoformat(),
        end_utc=e_utc.isoformat(),
    )
    if df_all.empty:
        return pd.DataFrame(), 0, 0

    ts_col = pd.to_datetime(df_all["timestamp"], utc=True)
    win_df = df_all[ts_col >= s_utc]
    if win_df.empty:
        return pd.DataFrame(), 0, 0

    raw_count = len(win_df)
    if raw_count > max_bars:
        win_df = win_df.tail(max_bars)
        cutoff = pd.to_datetime(win_df["timestamp"].iloc[0], utc=True)
        pre_df = df_all[ts_col < cutoff].tail(warmup_count)
    else:
        pre_df = df_all[ts_col < s_utc].tail(warmup_count)

    combined = pd.concat([pre_df, win_df], ignore_index=True)
    return combined, len(pre_df), raw_count


def _render_saved_trade_replay(db: DatabaseManager, data_mgr: DataManager) -> None:
    runs = db.list_backtests()
    if not runs:
        st.info(
            "No saved backtests yet. Run a backtest in **Backtesting Workspace**, "
            "or switch above to **Free Market Chart Replay** to replay any historical dataset."
        )
        return

    run_labels = {
        r["backtest_id"]: f"{r['backtest_id']} | {r['symbol']} {r['timeframe'].upper()} | {r['strategy_id']}"
        for r in runs
    }
    chosen_bt = st.selectbox("Select Saved Backtest", list(run_labels.keys()), format_func=lambda k: run_labels[k])
    run = next(r for r in runs if r["backtest_id"] == chosen_bt)
    trades = db.get_backtest_trades(chosen_bt)
    if not trades:
        st.warning("This backtest has 0 closed trades.")
        return

    if st.session_state.get("replay_bt_id") != chosen_bt:
        st.session_state["replay_bt_id"] = chosen_bt
        st.session_state["replay_trade_idx"] = 0

    idx = int(st.session_state.get("replay_trade_idx", 0))
    idx = max(0, min(len(trades) - 1, idx))

    nav1, nav2, nav3, nav4 = st.columns([1, 2, 1, 1.5])
    if nav1.button("← Previous Trade", width="stretch") and idx > 0:
        idx -= 1
        st.session_state["replay_trade_idx"] = idx
    if nav3.button("Next Trade →", width="stretch") and idx < len(trades) - 1:
        idx += 1
        st.session_state["replay_trade_idx"] = idx

    chosen_idx = nav2.selectbox(
        "Jump to Trade",
        list(range(len(trades))),
        index=idx,
        format_func=lambda i: f"#{i + 1} {trades[i]['direction'].upper()} @ {trades[i]['entry_time_utc'][:16]} (${trades[i]['net_pnl_usd']:+,.2f})",
    )
    if chosen_idx != idx:
        idx = int(chosen_idx)
        st.session_state["replay_trade_idx"] = idx

    datasets = data_mgr.list_datasets()
    sym = run["symbol"]
    avail_tfs = [d["timeframe"] for d in datasets if d["symbol"] == sym]
    if not avail_tfs:
        avail_tfs = [run["timeframe"]]
    default_tf_idx = avail_tfs.index(run["timeframe"]) if run["timeframe"] in avail_tfs else 0
    view_tf = nav4.selectbox("Chart Timeframe", avail_tfs, index=default_tf_idx, format_func=str.upper)

    trade = trades[idx]
    ent_ts = pd.Timestamp(trade["entry_time_utc"])
    ex_ts = pd.Timestamp(trade["exit_time_utc"])
    tf_mins = TIMEFRAME_MINUTES[view_tf]
    pad_before = max(pd.Timedelta(minutes=tf_mins * 60), pd.Timedelta(days=5))
    pad_after = max(pd.Timedelta(minutes=tf_mins * 30), pd.Timedelta(days=3))

    df_slice, warmup_bars, _ = _load_window_with_warmup(
        data_mgr=data_mgr,
        sym=sym,
        tf=view_tf,
        start_ts=ent_ts - pad_before,
        end_ts=ex_ts + pad_after,
        max_bars=600,
    )
    if df_slice.empty:
        st.warning("No historical candles found for this trade window on the selected timeframe.")
        return

    c_opt1, c_opt2, c_opt3, c_opt4, c_opt5 = st.columns(5)
    show_sma = c_opt1.checkbox("SMA 20 & SMA 80", value=True, key="tv_bt_sma")
    show_smc = c_opt2.checkbox("SMC (BOS/CHOCH/FVG/OB/Sweeps)", value=True, key="tv_bt_smc")
    show_sess = c_opt3.checkbox("Session Backgrounds", value=True, key="tv_bt_sess")
    show_pd = c_opt4.checkbox("PDH / PDL", value=True, key="tv_bt_pd")
    start_pre_entry = c_opt5.checkbox("Start Replay Before Entry", value=True, key="tv_bt_pre")

    displayed_df = render_tv_chart_replay(
        df_candles=df_slice,
        symbol=sym,
        timeframe=view_tf,
        trade=trade,
        price_decimals=_get_price_decimals(sym),
        show_smc=show_smc,
        show_sessions=show_sess,
        show_pdh_pdl=show_pd,
        show_sma=show_sma,
        warmup_bars=warmup_bars,
        start_pre_entry=start_pre_entry,
        replay_context_key=f"bt_{chosen_bt}_{idx}",
        height=640,
    )

    st.subheader("Trade Explanation & Execution Verification")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Direction / Lots", f"{trade['direction'].upper()} · {trade['position_size_lots']:.2f}")
    e2.metric("Entry -> Exit", f"{trade['entry_price']} → {trade['exit_price']}")
    e3.metric("Net P&L / R", f"${trade['net_pnl_usd']:+,.2f}", f"{trade.get('r_multiple') or 0:+.2f}R")
    e4.metric("Costs / Duration", f"${trade['trading_costs_usd']:.2f}", f"{trade.get('duration_bars', 1)} bars")

    st.markdown(
        f"- **Entry Reason:** {trade.get('entry_reason')}\n"
        f"- **Exit Reason:** {trade.get('exit_reason')} *(resolution: `{trade.get('resolution_method', 'single_bar')}`)*\n"
        f"- **Session:** `{trade.get('session_name', 'Unknown')}` | **SL:** `{trade['stop_loss']}` | **TP:** `{trade['take_profit']}`"
    )

    with st.expander(f"Exact Historical Candles Loaded ({len(displayed_df)} bars)"):
        cols = ["timestamp", "open", "high", "low", "close", "volume", "sma_20", "sma_80", "primary_session", "pdh", "pdl"]
        show_cols = [c for c in cols if c in displayed_df.columns]
        st.dataframe(displayed_df[show_cols], width="stretch", hide_index=True)


def _render_free_market_replay(data_mgr: DataManager) -> None:
    datasets = data_mgr.list_datasets()
    if not datasets:
        st.warning("No cleaned historical datasets found in Data Management.")
        return

    symbols = sorted({d["symbol"] for d in datasets})
    default_sym_idx = symbols.index("XAUUSD") if "XAUUSD" in symbols else 0

    fc1, fc2, fc3, fc4 = st.columns([1.2, 1.0, 1.2, 1.2])
    sym = fc1.selectbox("Instrument", symbols, index=default_sym_idx, key="free_replay_sym")
    avail_tfs = [d["timeframe"] for d in datasets if d["symbol"] == sym]
    default_tf_idx = avail_tfs.index("h1") if "h1" in avail_tfs else 0
    tf = fc2.selectbox("Timeframe", avail_tfs, index=default_tf_idx, format_func=str.upper, key="free_replay_tf")

    ds_meta = next(d for d in datasets if d["symbol"] == sym and d["timeframe"] == tf)
    min_dt = pd.Timestamp(ds_meta["start_utc"]).date()
    max_dt = pd.Timestamp(ds_meta["end_utc"]).date()
    if st.session_state.get("free_replay_sym_prev") != sym:
        st.session_state["free_replay_sym_prev"] = sym
        st.session_state["free_replay_start"] = max(min_dt, (pd.Timestamp(max_dt) - pd.Timedelta(days=90)).date())
        st.session_state["free_replay_end"] = max_dt

    default_start = max(min_dt, min(max_dt, st.session_state.get("free_replay_start", max(min_dt, (pd.Timestamp(max_dt) - pd.Timedelta(days=90)).date()))))
    default_end = max(min_dt, min(max_dt, st.session_state.get("free_replay_end", max_dt)))

    start_date = fc3.date_input("Start Date (UTC)", value=default_start, min_value=min_dt, max_value=max_dt, key="free_replay_start")
    end_date = fc4.date_input("End Date (UTC)", value=default_end, min_value=min_dt, max_value=max_dt, key="free_replay_end")

    max_bars = 5000
    df_slice, warmup_bars, raw_count = _load_window_with_warmup(
        data_mgr=data_mgr,
        sym=sym,
        tf=tf,
        start_ts=pd.Timestamp(start_date, tz="UTC"),
        end_ts=pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1),
        max_bars=max_bars,
    )
    if df_slice.empty:
        st.warning("No historical candles found in the selected date window.")
        return

    if raw_count > max_bars:
        st.caption(f"Window has {raw_count:,} bars; showing the latest {max_bars} bars for smooth Bar Replay.")

    o1, o2, o3, o4 = st.columns(4)
    show_sma = o1.checkbox("SMA 20 & SMA 80", value=True, key="tv_free_sma")
    show_smc = o2.checkbox("SMC (BOS/CHOCH/FVG/OB/Sweeps)", value=True, key="tv_free_smc")
    show_sess = o3.checkbox("Session Backgrounds", value=True, key="tv_free_sess")
    show_pd = o4.checkbox("PDH / PDL", value=True, key="tv_free_pd")

    displayed_df = render_tv_chart_replay(
        df_candles=df_slice,
        symbol=sym,
        timeframe=tf,
        trade=None,
        price_decimals=_get_price_decimals(sym),
        show_smc=show_smc,
        show_sessions=show_sess,
        show_pdh_pdl=show_pd,
        show_sma=show_sma,
        warmup_bars=warmup_bars,
        start_pre_entry=False,
        replay_context_key=f"free_{sym}",
        height=640,
    )

    with st.expander(f"Exact Historical Candles Loaded ({len(displayed_df)} bars)"):
        cols = ["timestamp", "open", "high", "low", "close", "volume", "sma_20", "sma_80", "primary_session", "pdh", "pdl"]
        show_cols = [c for c in cols if c in displayed_df.columns]
        st.dataframe(displayed_df[show_cols], width="stretch", hide_index=True)


def render_chart_replay(db: DatabaseManager, data_mgr: DataManager) -> None:
    """Render TradingView-style interactive Bar Replay and Trade Verification."""
    st.title("Chart Replay")
    st.caption(
        "TradingView-style interactive candlestick replay on real historical Dukascopy data — "
        "Cut-to-Bar, Play/Pause (0.5x–10x), step controls, zoom/pan, crosshair OHLCV HUD, and causal SMC overlays."
    )

    mode = st.radio(
        "Replay Mode",
        ["Saved Backtest Trade Replay", "Free Market Chart Replay"],
        horizontal=True,
        key="chart_replay_mode",
    )
    if mode == "Saved Backtest Trade Replay":
        _render_saved_trade_replay(db, data_mgr)
    else:
        _render_free_market_replay(data_mgr)

