from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import THEME
from src.analytics.optimization_engine import run_parameter_search, run_walk_forward_analysis
from src.core.database_manager import DatabaseManager
from src.core.instrument_specs import InstrumentRegistry
from src.data.data_manager import DataManager
from src.strategy.schema import StrategySpec
from src.strategy.strategy_engine import get_builtin_presets


def render_strategy_optimization(
    db: DatabaseManager,
    data_mgr: DataManager,
    registry: InstrumentRegistry,
) -> None:
    """Render Parameter Optimization, Walk-Forward Analysis & Robustness Testing."""
    st.title("Strategy Optimization")
    st.caption(
        "Grid/Random parameter search, Walk-Forward IS/OOS validation, Monte Carlo robustness, "
        "market regime breakdown, and automated overfitting warnings."
    )

    datasets = data_mgr.list_datasets()
    avail_syms = [s for s in registry.list_symbols() if any(d["symbol"] == s for d in datasets)]
    c1, c2, c3, c4 = st.columns(4)
    symbol = c1.selectbox("Instrument", avail_syms, index=0, key="opt_sym")
    tfs = [d["timeframe"] for d in datasets if d["symbol"] == symbol]
    tf = c2.selectbox("Timeframe", tfs, index=tfs.index("h1") if "h1" in tfs else 0, format_func=str.upper, key="opt_tf")
    ds_meta = next(d for d in datasets if d["symbol"] == symbol and d["timeframe"] == tf)
    start_d = c3.text_input("Start (UTC)", value=max(ds_meta["start_utc"][:10], "2023-01-01"), key="opt_sd")
    end_d = c4.text_input("End (UTC)", value=ds_meta["end_utc"][:10], key="opt_ed")

    presets = get_builtin_presets(symbol=symbol, timeframe=tf)
    saved_map = {}
    for row in db.list_strategies():
        sd = db.load_strategy_spec_dict(row["strategy_id"])
        if sd:
            loaded = StrategySpec.from_dict(sd)
            if loaded.strategy_type != "python_callable":
                saved_map[f"[Saved] {loaded.name}"] = loaded
    all_strats = {**presets, **saved_map}
    chosen_name = st.selectbox("Base Strategy", list(all_strats.keys()), key="opt_st")
    base_strat = all_strats[chosen_name]

    o1, o2, o3, o4 = st.columns(4)
    sl_txt = o1.text_input("SL Values (comma-sep)", value="1.0, 1.5, 2.0", key="opt_sl")
    tp_txt = o2.text_input("TP R:R Values (comma-sep)", value="1.5, 2.0, 3.0", key="opt_tp")
    rk_txt = o3.text_input("Risk % Values (comma-sep)", value="0.5, 1.0", key="opt_rk")
    search_mode = o4.selectbox("Search Mode", ["grid", "random"], key="opt_mode")

    sess_opts = st.multiselect(
        "Session Sets to Compare",
        ["All", "London", "New York", "London-NY Overlap"],
        default=["All", "London"],
        key="opt_sess",
    )
    sess_tuples = [() if s == "All" else (s,) for s in (sess_opts or ["All"])]

    tab_search, tab_wf = st.tabs(["Parameter Search & Sensitivity", "Walk-Forward IS/OOS Analysis"])

    with tab_search:
        if st.button("Run Parameter Robustness Search", type="primary", key="opt_run"):
            sl_vals = [float(x.strip()) for x in sl_txt.split(",") if x.strip()]
            tp_vals = [float(x.strip()) for x in tp_txt.split(",") if x.strip()]
            rk_vals = [float(x.strip()) for x in rk_txt.split(",") if x.strip()]
            df_ohlcv = data_mgr.load_candles(symbol, tf, start_utc=start_d, end_utc=end_d)
            with st.spinner(f"Evaluating parameter space on {len(df_ohlcv):,} candles..."):
                rep = run_parameter_search(
                    df=df_ohlcv,
                    base_strategy=base_strat,
                    sl_values=sl_vals,
                    tp_values=tp_vals,
                    risk_values=rk_vals,
                    session_sets=sess_tuples,
                    mode=search_mode,
                    registry=registry,
                )
            st.session_state["last_opt_rep"] = rep

        rep = st.session_state.get("last_opt_rep")
        if rep is not None:
            for w in rep.overfitting_warnings:
                st.warning(w)
            st.markdown("**Ranked Parameter Configurations (Sorted by Risk-Adjusted Robustness Score, not Raw Profit)**")
            st.dataframe(rep.results_table, width="stretch", hide_index=True)

            if rep.regime_breakdown:
                st.subheader("Market Regime Performance (Top Robust Configuration)")
                st.dataframe(pd.DataFrame(rep.regime_breakdown), width="stretch", hide_index=True)
            if rep.monte_carlo_summary:
                st.subheader("Monte Carlo Bootstrap Summary (Top Configuration)")
                st.json(rep.monte_carlo_summary)

    with tab_wf:
        wf1, wf2 = st.columns(2)
        n_folds = int(wf1.number_input("Walk-Forward Folds", 2, 8, 3, 1, key="wf_folds"))
        is_ratio = wf2.slider("In-Sample Split Ratio", 0.5, 0.85, 0.70, 0.05, key="wf_ratio")
        if st.button("Run Walk-Forward Analysis", type="primary", key="wf_run"):
            sl_vals = [float(x.strip()) for x in sl_txt.split(",") if x.strip()]
            tp_vals = [float(x.strip()) for x in tp_txt.split(",") if x.strip()]
            df_ohlcv = data_mgr.load_candles(symbol, tf, start_utc=start_d, end_utc=end_d)
            with st.spinner("Running rolling In-Sample -> Out-of-Sample folds..."):
                folds, wf_warns = run_walk_forward_analysis(
                    df=df_ohlcv,
                    base_strategy=base_strat,
                    sl_values=sl_vals,
                    tp_values=tp_vals,
                    n_folds=n_folds,
                    is_ratio=is_ratio,
                    registry=registry,
                )
            st.session_state["last_wf"] = (folds, wf_warns)

        if "last_wf" in st.session_state:
            folds, wf_warns = st.session_state["last_wf"]
            for w in wf_warns:
                st.warning(w)
            if folds:
                df_wf = pd.DataFrame([f.__dict__ for f in folds])
                st.dataframe(df_wf, width="stretch", hide_index=True)
                fig = go.Figure()
                fig.add_trace(go.Bar(x=[f"Fold {f.fold}" for f in folds], y=[f.is_net_usd for f in folds], name="IS Net ($)", marker_color=THEME["secondary_grey"]))
                fig.add_trace(go.Bar(x=[f"Fold {f.fold}" for f in folds], y=[f.oos_net_usd for f in folds], name="OOS Net ($)", marker_color=THEME["primary_fuchsia"]))
                fig.update_layout(barmode="group", template="plotly_dark", paper_bgcolor=THEME["dark_grey"], plot_bgcolor=THEME["dark_grey"], height=300, title="In-Sample vs Out-of-Sample Net Profit")
                st.plotly_chart(fig, width="stretch")
