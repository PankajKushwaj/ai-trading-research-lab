from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import SUPPORTED_INSTRUMENTS, THEME
from src.analytics.correlation_engine import (
    analyze_portfolio_usd_exposure,
    compute_returns_correlation,
    compute_rolling_correlations,
)
from src.core.instrument_specs import InstrumentRegistry
from src.data.data_manager import DataManager
from src.engine.portfolio_manager import MultiInstrumentPortfolioRunner
from src.strategy.strategy_engine import get_builtin_presets


def render_correlation_dashboard(
    data_mgr: DataManager,
    registry: InstrumentRegistry,
) -> None:
    """Render USD Exposure, Rolling Correlation Analysis, and Multi-Instrument Portfolio Testing."""
    st.title("Correlation Dashboard")
    st.caption(
        "Real historical return correlations across XAUUSD & major USD FX pairs, "
        "rolling 20d/50d/100d correlations, directional USD exposure, and multi-instrument testing."
    )

    c1, c2, c3 = st.columns([2, 1, 1])
    selected_syms = c1.multiselect(
        "Instruments",
        list(SUPPORTED_INSTRUMENTS),
        default=list(SUPPORTED_INSTRUMENTS),
    )
    start_date = c2.text_input("Start Date (UTC)", value="2020-01-01")
    end_date = c3.text_input("End Date (UTC)", value="2026-11-27")

    if len(selected_syms) < 2:
        st.warning("Select at least 2 instruments.")
        return

    try:
        report = compute_returns_correlation(
            data_mgr=data_mgr,
            symbols=selected_syms,
            timeframe="d1",
            start_utc=start_date,
            end_utc=end_date,
        )
    except Exception as exc:
        st.error(f"Correlation error: {exc}")
        return

    st.info(f"{report.disclosure} (Sample: **{report.sample_days}** overlapping trading days).")

    tab_mat, tab_roll, tab_exp, tab_port = st.tabs(
        [
            "Correlation Matrix",
            "Rolling Correlation (20/50/100d)",
            "USD Exposure Analyzer",
            "Multi-Instrument Portfolio Backtest",
        ]
    )

    with tab_mat:
        mat = report.correlation_matrix
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=mat.values,
                x=mat.columns.tolist(),
                y=mat.index.tolist(),
                zmin=-1.0,
                zmax=1.0,
                colorscale=[[0.0, THEME["loss_red"]], [0.5, THEME["secondary_grey"]], [1.0, THEME["profit_green"]]],
                text=mat.values,
                texttemplate="%{text:.2f}",
            )
        )
        fig_hm.update_layout(
            template="plotly_dark",
            paper_bgcolor=THEME["dark_grey"],
            plot_bgcolor=THEME["dark_grey"],
            height=460,
            title=f"Daily Return Correlation Matrix ({report.start_utc[:10]} → {report.end_utc[:10]})",
        )
        st.plotly_chart(fig_hm, width="stretch")

    with tab_roll:
        rc1, rc2 = st.columns(2)
        sym_a = rc1.selectbox("Instrument A", report.symbols, index=0, key="roll_a")
        sym_b = rc2.selectbox("Instrument B", report.symbols, index=min(1, len(report.symbols) - 1), key="roll_b")
        rolling = compute_rolling_correlations(report.returns_df, sym_a, sym_b, windows=(20, 50, 100))

        fig_r = go.Figure()
        for col, clr, lbl in (
            ("corr_20d", THEME["primary_fuchsia"], "20-Day"),
            ("corr_50d", THEME["white"], "50-Day"),
            ("corr_100d", THEME["profit_green"], "100-Day"),
        ):
            fig_r.add_trace(go.Scatter(x=rolling.index, y=rolling[col], mode="lines", name=lbl, line=dict(color=clr, width=1.6)))
        fig_r.add_hline(y=0.0, line_dash="dot", line_color=THEME["muted_text"])
        fig_r.update_layout(
            template="plotly_dark",
            paper_bgcolor=THEME["dark_grey"],
            plot_bgcolor=THEME["dark_grey"],
            height=400,
            title=f"Rolling Correlation: {sym_a} vs {sym_b}",
            yaxis=dict(range=[-1.05, 1.05], title="Correlation (ρ)"),
        )
        st.plotly_chart(fig_r, width="stretch")

    with tab_exp:
        st.markdown("**Simulate Active Multi-Pair Positions to Audit Actual Directional USD Exposure**")
        n_pos = int(st.number_input("Number of Open Positions", 1, 8, 3, 1, key="usd_npos"))
        positions = []
        default_syms = ["XAUUSD", "EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]
        for i in range(n_pos):
            pc1, pc2, pc3, pc4 = st.columns(4)
            psym = pc1.selectbox(f"Pos {i+1} Symbol", report.symbols, index=i % len(report.symbols), key=f"ps_{i}")
            pdir = pc2.selectbox(f"Pos {i+1} Dir", ["long", "short"], index=0, key=f"pd_{i}")
            plots = pc3.number_input(f"Pos {i+1} Lots", 0.01, 50.0, 0.5, 0.1, key=f"pl_{i}")
            def_px = 2650.0 if psym == "XAUUSD" else (152.0 if psym == "USDJPY" else 1.10)
            ppx = pc4.number_input(f"Pos {i+1} Price", 0.0001, 100000.0, def_px, key=f"pp_{i}")
            positions.append({"symbol": psym, "direction": pdir, "lots": plots, "price": ppx})

        exp = analyze_portfolio_usd_exposure(positions, registry, corr_matrix=report.correlation_matrix)
        st.info(exp.disclosure)
        ec1, ec2, ec3 = st.columns(3)
        ec1.metric("Gross Portfolio Notional", f"${exp.gross_notional_usd:,.2f}")
        ec2.metric("Net Directional USD Exposure", f"${exp.net_usd_exposure_usd:+,.2f}", exp.net_usd_direction)
        ec3.metric("Correlation Warnings", f"{len(exp.correlated_warnings)}")

        for w in exp.correlated_warnings:
            st.warning(w)
        st.dataframe(
            pd.DataFrame([{"Currency": k, "Net Exposure (USD)": v} for k, v in exp.currency_exposures_usd.items()]),
            width="stretch",
            hide_index=True,
        )

    with tab_port:
        st.markdown("**Run Strategy Across Multiple Instruments & Inspect Individual + Portfolio Results**")
        pc1, pc2, pc3 = st.columns(3)
        port_syms = pc1.multiselect("Portfolio Instruments", report.symbols, default=report.symbols[:3], key="mp_syms")
        port_tf = pc2.selectbox("Timeframe", ["h1", "d1", "m15"], index=0, format_func=str.upper, key="mp_tf")
        presets = get_builtin_presets(symbol=port_syms[0] if port_syms else "XAUUSD", timeframe=port_tf)
        port_strat_name = pc3.selectbox("Strategy Preset", list(presets.keys()), key="mp_st")

        if st.button("Run Multi-Instrument Portfolio Test", type="primary", key="mp_run"):
            runner = MultiInstrumentPortfolioRunner(data_mgr=data_mgr, registry=registry)
            with st.spinner("Running multi-instrument backtests..."):
                p_res = runner.run_portfolio(
                    base_strategy=presets[port_strat_name],
                    symbols=port_syms,
                    timeframe=port_tf,
                    start_utc=start_date,
                    end_utc=end_date,
                    initial_balance=10_000.0,
                )
            st.session_state["last_port_res"] = p_res

        p_res = st.session_state.get("last_port_res")
        if p_res is not None:
            ca = p_res.combined_analytics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Portfolio Net Profit", f"${ca.net_profit_usd:,.2f}", f"{ca.net_return_pct:+.2f}%")
            m2.metric("Total Trades", f"{ca.total_trades}", f"WR {ca.win_rate_pct:.1f}%")
            m3.metric("Portfolio PF", f"{ca.profit_factor or 0:.2f}")
            m4.metric("Portfolio Max DD", f"{ca.max_drawdown_pct:.2f}%")

            fig_peq = go.Figure()
            fig_peq.add_trace(
                go.Scatter(
                    x=p_res.combined_equity_curve["timestamp"],
                    y=p_res.combined_equity_curve["equity"],
                    mode="lines",
                    line=dict(color=THEME["primary_fuchsia"], width=2),
                    name="Portfolio Equity",
                )
            )
            fig_peq.update_layout(
                template="plotly_dark",
                paper_bgcolor=THEME["dark_grey"],
                plot_bgcolor=THEME["dark_grey"],
                height=320,
                title="Combined Multi-Instrument Portfolio Equity Curve",
            )
            st.plotly_chart(fig_peq, width="stretch")

            inst_rows = []
            for sym_k, r in p_res.per_instrument.items():
                a = r.analytics
                inst_rows.append(
                    {
                        "Instrument": sym_k,
                        "Trades": a.total_trades,
                        "Win Rate %": a.win_rate_pct,
                        "Net Profit ($)": a.net_profit_usd,
                        "Profit Factor": a.profit_factor,
                        "Max DD %": a.max_drawdown_pct,
                        "Sharpe": a.sharpe_ratio,
                    }
                )
            st.dataframe(pd.DataFrame(inst_rows), width="stretch", hide_index=True)
