from __future__ import annotations

import json
import uuid

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import THEME
from src.analytics.prop_firm_simulator import (
    PropFirmRules,
    get_default_prop_profiles,
    simulate_prop_firm_challenge,
)
from src.analytics.report_generator import export_prop_evaluation_pdf_bytes
from src.core.database_manager import DatabaseManager


def render_prop_firm_simulator(db: DatabaseManager) -> None:
    """Render the interactive Prop Firm Evaluation Simulator."""
    st.title("Prop Firm Simulator")
    st.caption(
        "Simulate any saved backtest against customizable prop firm rules (static/trailing DD, "
        "daily DD, consistency, min/max trading days, weekend/news restrictions)."
    )

    runs = db.list_backtests()
    if not runs:
        st.info("No saved backtests yet. Run a backtest in **Backtesting Workspace** first.")
        return

    presets = get_default_prop_profiles()
    saved_profiles = db.list_prop_profiles()
    all_profiles: dict[str, PropFirmRules] = dict(presets)
    for row in saved_profiles:
        cfg = json.loads(row["config_json"])
        if "news_blackout_windows_utc" in cfg and isinstance(cfg["news_blackout_windows_utc"], list):
            cfg["news_blackout_windows_utc"] = tuple(tuple(x) for x in cfg["news_blackout_windows_utc"])
        all_profiles[f"[Saved] {row['name']}"] = PropFirmRules(**cfg)

    col_sel1, col_sel2 = st.columns(2)
    chosen_bt = col_sel1.selectbox(
        "Select Backtest Trades",
        [r["backtest_id"] for r in runs],
        format_func=lambda bid: next(
            f"{r['backtest_id']} | {r['symbol']} {r['timeframe'].upper()} | {r['strategy_id']}"
            for r in runs
            if r["backtest_id"] == bid
        ),
    )
    chosen_prof_key = col_sel2.selectbox("Load Prop Firm Profile", list(all_profiles.keys()))
    base_rules = all_profiles[chosen_prof_key]

    with st.expander("Customize Prop Firm Challenge Rules", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        p_name = c1.text_input("Profile Name", value=base_rules.name)
        init_bal = c2.number_input("Starting Balance ($)", 1000.0, 2_000_000.0, float(base_rules.starting_balance), 5000.0)
        target_pct = c3.number_input("Profit Target %", 1.0, 50.0, float(base_rules.profit_target_pct), 1.0)
        daily_dd = c4.number_input("Daily Drawdown %", 0.5, 20.0, float(base_rules.daily_dd_pct), 0.5)

        c5, c6, c7, c8 = st.columns(4)
        overall_dd = c5.number_input("Max Overall DD %", 1.0, 30.0, float(base_rules.max_overall_dd_pct), 0.5)
        trailing = c6.checkbox("Trailing Overall DD", value=base_rules.trailing_dd)
        min_days = int(c7.number_input("Min Trading Days", 0, 60, int(base_rules.min_trading_days), 1))
        max_days = int(c8.number_input("Max Trading Days", 1, 365, int(base_rules.max_trading_days), 5))

        c9, c10, c11, c12 = st.columns(4)
        risk_trade = c9.number_input("Rescale Risk/Trade % (0=actual)", 0.0, 10.0, float(base_rules.risk_per_trade_pct or 0.0), 0.25)
        max_open = c10.number_input("Max Open Risk %", 0.25, 20.0, float(base_rules.max_open_risk_pct or 2.0), 0.25)
        cons_cap = c11.number_input("Consistency Cap % (0=off)", 0.0, 100.0, float(base_rules.consistency_max_day_share_pct or 0.0), 5.0)
        no_wknd = c12.checkbox("Block Weekend Holding", value=base_rules.block_weekend_holding)

    rules = PropFirmRules(
        name=p_name.strip() or "Custom Profile",
        starting_balance=float(init_bal),
        profit_target_pct=float(target_pct),
        daily_dd_pct=float(daily_dd),
        max_overall_dd_pct=float(overall_dd),
        trailing_dd=bool(trailing),
        min_trading_days=min_days,
        max_trading_days=max_days,
        risk_per_trade_pct=float(risk_trade) if risk_trade > 0 else None,
        max_open_risk_pct=float(max_open),
        consistency_max_day_share_pct=float(cons_cap) if cons_cap > 0 else None,
        block_weekend_holding=bool(no_wknd),
    )

    b1, b2 = st.columns(2)
    if b1.button("Save Prop Firm Profile", type="secondary", width="stretch"):
        db.save_prop_profile(f"PF-{uuid.uuid4().hex[:8]}", rules.name, rules.to_dict())
        st.success(f"Saved prop firm profile `{rules.name}`.")

    if b2.button("Run Prop Firm Simulation", type="primary", width="stretch"):
        trades = db.get_backtest_trades(chosen_bt)
        sim = simulate_prop_firm_challenge(trades, rules)
        st.session_state["last_prop_sim"] = sim

    sim = st.session_state.get("last_prop_sim")
    if sim is not None:
        st.subheader(f"Evaluation Outcome: {sim.status}")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Status", sim.status, f"{sim.profit_target_progress_pct:.1f}% Target")
        m2.metric("Final Balance", f"${sim.final_balance:,.2f}", f"${sim.net_profit_usd:+,.2f}")
        m3.metric("Remaining Loss Buffer", f"${sim.remaining_allowable_loss_usd:,.2f}")
        m4.metric("Best / Worst Day", f"${sim.best_trading_day_usd:+,.2f}", f"Worst ${sim.worst_trading_day_usd:+,.2f}")
        m5.metric("Rule Violations", f"{sim.daily_violations + sim.overall_dd_violations + sim.other_violations}", f"Daily={sim.daily_violations}, DD={sim.overall_dd_violations}")

        if sim.daily_summary:
            df_d = pd.DataFrame(sim.daily_summary)
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=df_d["day"],
                        y=df_d["pnl_usd"],
                        marker_color=[THEME["profit_green"] if v >= 0 else THEME["loss_red"] for v in df_d["pnl_usd"]],
                        name="Daily P&L",
                    )
                ]
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor=THEME["dark_grey"],
                plot_bgcolor=THEME["dark_grey"],
                height=300,
                title="Daily Evaluation P&L ($)",
            )
            st.plotly_chart(fig, width="stretch")

        if sim.violation_history:
            st.subheader("Rule Violation History")
            st.dataframe(pd.DataFrame(sim.violation_history), width="stretch", hide_index=True)

        st.download_button(
            "Export Prop Evaluation Report (PDF)",
            data=export_prop_evaluation_pdf_bytes(sim),
            file_name="prop_firm_evaluation_report.pdf",
            mime="application/pdf",
        )
