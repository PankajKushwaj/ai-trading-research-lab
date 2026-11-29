from __future__ import annotations

import traceback
import uuid

import streamlit as st

from config.settings import SUPPORTED_TIMEFRAMES
from src.core.database_manager import DatabaseManager
from src.core.instrument_specs import InstrumentRegistry
from src.core.risk_manager import RiskConfig
from src.data.data_manager import DataManager
from src.engine.backtest_engine import BacktestEngine
from src.strategy.python_runner import (
    DEFAULT_PYTHON_STRATEGY_TEMPLATE,
    validate_python_strategy_ast,
)
from src.strategy.schema import StrategySpec


def render_python_strategy_editor(
    db: DatabaseManager,
    data_mgr: DataManager,
    registry: InstrumentRegistry,
) -> None:
    """Render Method C: Restricted Python Strategy Editor with versioning & debugger."""
    st.title("Python Strategy Editor")
    st.caption(
        "Write custom causal Python strategies and indicators. Executed inside an AST-validated "
        "RestrictedPython sandbox with zero future candle access and no system/file access."
    )

    saved_py = [s for s in db.list_strategies() if s["creation_method"] == "python"]
    with st.sidebar:
        st.subheader("Saved Python Strategies")
        if saved_py:
            chosen = st.selectbox("Load Strategy", ["<New Template>"] + [s["strategy_id"] for s in saved_py])
            if chosen != "<New Template>" and st.button("Load Selected Version"):
                loaded = db.load_strategy_spec_dict(chosen)
                if loaded:
                    st.session_state["py_name"] = loaded["name"]
                    st.session_state["py_id"] = loaded["strategy_id"]
                    st.session_state["py_code"] = loaded.get("python_code") or DEFAULT_PYTHON_STRATEGY_TEMPLATE
                    st.rerun()

    c1, c2, c3, c4 = st.columns(4)
    name = c1.text_input("Strategy Name", value=st.session_state.get("py_name", "Custom Python EMA Cross"), key="py_name_inp")
    strat_id = c2.text_input("Strategy ID", value=st.session_state.get("py_id", f"PY-{uuid.uuid4().hex[:6]}"), key="py_id_inp")
    symbol = c3.selectbox("Symbol", registry.list_symbols(), index=0, key="py_sym")
    timeframe = c4.selectbox("Timeframe", SUPPORTED_TIMEFRAMES, index=4, format_func=str.upper, key="py_tf")

    code = st.text_area(
        "Python Strategy Code (`compute_indicators(df, params)` + `on_bar(ctx, state)`)",
        value=st.session_state.get("py_code", DEFAULT_PYTHON_STRATEGY_TEMPLATE),
        height=380,
        key="py_code_area",
    )

    col_v, col_t, col_s = st.columns(3)
    if col_v.button("Validate Syntax & Security", type="secondary", width="stretch"):
        res = validate_python_strategy_ast(code)
        if res.valid:
            st.success(f"Validation passed (on_bar={res.has_on_bar}, compute_indicators={res.has_compute_indicators}).")
        else:
            for err in res.errors:
                st.error(err)

    if col_t.button("Dry-Run on Last 500 Candles", type="primary", width="stretch"):
        try:
            res = validate_python_strategy_ast(code)
            if not res.valid:
                for err in res.errors:
                    st.error(err)
            else:
                df_sample = data_mgr.load_candles(symbol, timeframe).tail(500)
                spec = StrategySpec(
                    strategy_id=strat_id.strip(),
                    name=name.strip(),
                    creation_method="python",
                    symbol=symbol,
                    timeframe=timeframe,
                    strategy_type="python_callable",
                    python_code=code,
                    risk=RiskConfig(risk_mode="percent", risk_value=1.0),
                )
                bt = BacktestEngine(registry=registry).run(df=df_sample, strategy=spec)
                st.success(
                    f"Dry-run OK over {len(df_sample)} bars: {bt.analytics.total_trades} trades, "
                    f"Net=${bt.analytics.net_profit_usd:,.2f}, PF={bt.analytics.profit_factor}"
                )
        except Exception as exc:
            st.error(f"Execution error: {exc}")
            st.code(traceback.format_exc())

    if col_s.button("Save New Version to Library", type="primary", width="stretch"):
        res = validate_python_strategy_ast(code)
        if not res.valid:
            for err in res.errors:
                st.error(err)
        else:
            spec = StrategySpec(
                strategy_id=strat_id.strip(),
                name=name.strip(),
                creation_method="python",
                description=f"Restricted Python strategy on {symbol} {timeframe.upper()}",
                symbol=symbol,
                timeframe=timeframe,
                strategy_type="python_callable",
                python_code=code,
                risk=RiskConfig(risk_mode="percent", risk_value=1.0),
            )
            ver = db.save_strategy(spec, notes="Saved from Python Strategy Editor")
            st.success(f"Saved `{spec.name}` (`{spec.strategy_id}`) version **v{ver}**.")

    if strat_id:
        versions = db.get_strategy_versions(strat_id)
        if versions:
            with st.expander(f"Version History for `{strat_id}` ({len(versions)} versions)"):
                for v in versions:
                    st.markdown(f"- **v{v['version_number']}** ({v['created_at_utc']}): {v['notes']}")
