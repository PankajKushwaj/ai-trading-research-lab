from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.analytics.ai_analyst import analyze_backtest_with_ai
from src.core.ai_provider import GeminiProvider
from src.core.database_manager import DatabaseManager


def render_ai_analyst(db: DatabaseManager) -> None:
    """Render the AI Trading Analyst page powered by Gemini + measured SQLite facts."""
    st.title("AI Analyst")
    st.caption(
        "Quantitative post-backtest diagnostics distinguishing measured statistics from hypotheses. "
        "Never guarantees future profitability."
    )

    runs = db.list_backtests()
    if not runs:
        st.info("No saved backtests available. Run a backtest in **Backtesting Workspace** first.")
        return

    with st.expander("Gemini API Provider Configuration", expanded=False):
        key_inp = st.text_input("Optional Session Gemini API Key", type="password", key="analyst_key")
        prov = GeminiProvider(api_key=key_inp or None)
        if prov.is_configured():
            st.success(f"Gemini ready (`{prov.config.model_name}`).")
        else:
            st.info("No `GEMINI_API_KEY` set; running deterministic quantitative diagnostics.")

    ids = [r["backtest_id"] for r in runs]
    primary_id = st.selectbox(
        "Primary Backtest to Analyze",
        ids,
        format_func=lambda bid: next(
            f"{r['backtest_id']} | {r['symbol']} {r['timeframe'].upper()} | {r['strategy_id']}"
            for r in runs
            if r["backtest_id"] == bid
        ),
    )
    comp_ids = st.multiselect("Optional Comparison Backtests", [i for i in ids if i != primary_id])
    question = st.text_area(
        "Specific Analysis Question (optional)",
        placeholder="e.g., Why did drawdown spike? Which sessions hurt expectancy, and what robustness tests should I run?",
        height=80,
    )

    if st.button("Analyze Strategy Performance", type="primary", width="stretch"):
        primary_run = next(r for r in runs if r["backtest_id"] == primary_id)
        trades = db.get_backtest_trades(primary_id)
        comp_runs = [r for r in runs if r["backtest_id"] in comp_ids]
        with st.spinner("Analyzing measured trade records and performance patterns..."):
            report = analyze_backtest_with_ai(
                run_row=primary_run,
                trades=trades,
                comparison_runs=comp_runs,
                user_question=question,
                provider=prov,
            )
        st.session_state["last_analyst_rep"] = report

    rep = st.session_state.get("last_analyst_rep")
    if rep is not None:
        st.info(rep.hypotheses_disclaimer)
        st.subheader("Measured Quantitative Diagnostics")
        for f in rep.deterministic_findings:
            st.markdown(f"- {f}")

        if rep.measured_facts.get("session_breakdown"):
            st.markdown("**Session Breakdown (Measured)**")
            st.dataframe(pd.DataFrame(rep.measured_facts["session_breakdown"]), width="stretch", hide_index=True)

        st.subheader("AI Analyst Commentary" if rep.used_llm else "Offline Diagnostic Summary")
        st.markdown(rep.ai_narrative)
