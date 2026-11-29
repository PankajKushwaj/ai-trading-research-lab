from __future__ import annotations

import os

# Load .env before any other import that may read env vars
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"), override=False)

import streamlit as st

from config.settings import APP_NAME, APP_VERSION, THEME, ensure_app_directories
from src.auth.auth_manager import is_authenticated, logout
from src.auth.login_page import render_login_page

NAVIGATION_ITEMS: list[tuple[str, str]] = [
    ("Overview", "Active"),
    ("AI Strategy Lab", "Active"),
    ("Visual Strategy Builder", "Active"),
    ("Python Strategy Editor", "Active"),
    ("Historical Data Manager", "Active"),
    ("Backtesting Workspace", "Active"),
    ("Chart Replay", "Active"),
    ("Trade History", "Active"),
    ("Trading Calculators", "Active"),
    ("Risk Management", "Active"),
    ("Correlation Dashboard", "Active"),
    ("Prop Firm Simulator", "Active"),
    ("Strategy Optimization", "Active"),
    ("AI Analyst", "Active"),
    ("Reports and Settings", "Active"),
]


@st.cache_resource
def _get_registry():
    from src.core.instrument_specs import InstrumentRegistry

    return InstrumentRegistry()


def main() -> None:
    # ── Authentication gate ───────────────────────────────────────────────────
    # render_login_page calls st.set_page_config internally; the authenticated
    # branch calls it here. Streamlit only allows set_page_config once per run,
    # so we guard with the auth check first before importing heavy modules.
    if not is_authenticated():
        render_login_page()
        st.stop()

    from src.core.database_manager import DatabaseManager
    from src.data.data_manager import DataManager
    from src.ui.pages.ai_analyst_page import render_ai_analyst
    from src.ui.pages.ai_strategy_lab_page import render_ai_strategy_lab
    from src.ui.pages.backtesting_workspace import render_backtesting_workspace
    from src.ui.pages.chart_replay_page import render_chart_replay
    from src.ui.pages.correlation_dashboard_page import render_correlation_dashboard
    from src.ui.pages.data_manager_page import render_data_manager
    from src.ui.pages.overview import render_overview
    from src.ui.pages.prop_firm_simulator_page import render_prop_firm_simulator
    from src.ui.pages.python_strategy_editor_page import render_python_strategy_editor
    from src.ui.pages.reports_settings_page import render_reports_and_settings
    from src.ui.pages.risk_management_page import render_risk_management
    from src.ui.pages.strategy_optimization_page import render_strategy_optimization
    from src.ui.pages.trade_history_page import render_trade_history
    from src.ui.pages.trading_calculators_page import render_trading_calculators
    from src.ui.pages.visual_strategy_builder_page import render_visual_strategy_builder
    from src.ui.theme import apply_terminal_theme

    st.set_page_config(
        page_title=APP_NAME,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ensure_app_directories()
    apply_terminal_theme()

    db = DatabaseManager()
    data_mgr = DataManager(db=db)
    if not st.session_state.get("_cloud_bootstrapped"):
        if not data_mgr.list_datasets():
            from src.data.cloud_bootstrap import bootstrap_datasets_if_empty

            with st.spinner("Loading starter market datasets (XAUUSD & EURUSD H1/D1)..."):
                bootstrap_datasets_if_empty(data_mgr)
        st.session_state["_cloud_bootstrapped"] = True
    registry = _get_registry()

    with st.sidebar:
        st.markdown(
            f"<h2 style='color:{THEME['white']}; margin-bottom:2px;'>{APP_NAME}</h2>"
            f"<p style='color:{THEME['primary_fuchsia']}; font-weight:600; margin-top:0;'>"
            f"Forex &amp; Gold Terminal · v{APP_VERSION}</p>",
            unsafe_allow_html=True,
        )
        labels = [name for name, _ in NAVIGATION_ITEMS]
        selected_page = st.radio("Navigation", labels, index=0)

        st.divider()
        st.caption("All 15 Research Lab Modules Active.")
        st.divider()
        if st.button("🔒 Sign Out", use_container_width=True):
            logout()
            st.rerun()

    if selected_page == "Overview":
        render_overview(db=db, data_mgr=data_mgr, registry=registry)
    elif selected_page == "AI Strategy Lab":
        render_ai_strategy_lab(db=db, registry=registry)
    elif selected_page == "Visual Strategy Builder":
        render_visual_strategy_builder(db=db, registry=registry)
    elif selected_page == "Python Strategy Editor":
        render_python_strategy_editor(db=db, data_mgr=data_mgr, registry=registry)
    elif selected_page == "Historical Data Manager":
        render_data_manager(data_mgr=data_mgr)
    elif selected_page == "Backtesting Workspace":
        render_backtesting_workspace(db=db, data_mgr=data_mgr, registry=registry)
    elif selected_page == "Chart Replay":
        render_chart_replay(db=db, data_mgr=data_mgr)
    elif selected_page == "Trade History":
        render_trade_history(db=db)
    elif selected_page == "Trading Calculators":
        render_trading_calculators(registry=registry, data_mgr=data_mgr)
    elif selected_page == "Risk Management":
        render_risk_management(registry=registry)
    elif selected_page == "Correlation Dashboard":
        render_correlation_dashboard(data_mgr=data_mgr, registry=registry)
    elif selected_page == "Prop Firm Simulator":
        render_prop_firm_simulator(db=db)
    elif selected_page == "Strategy Optimization":
        render_strategy_optimization(db=db, data_mgr=data_mgr, registry=registry)
    elif selected_page == "AI Analyst":
        render_ai_analyst(db=db)
    elif selected_page == "Reports and Settings":
        render_reports_and_settings(db=db, registry=registry)


if __name__ == "__main__":
    main()
