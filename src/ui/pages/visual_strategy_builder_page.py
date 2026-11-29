from __future__ import annotations

import streamlit as st

from config.settings import SUPPORTED_TIMEFRAMES
from src.core.database_manager import DatabaseManager
from src.core.instrument_specs import InstrumentRegistry
from src.strategy.visual_builder import (
    AVAILABLE_OPERANDS,
    AVAILABLE_OPERATORS,
    build_visual_strategy_spec,
    explain_strategy_human,
)


def _rule_editor(prefix: str, default_left: str, default_op: str, default_right: str) -> list[dict]:
    count_key = f"{prefix}_count"
    if count_key not in st.session_state:
        st.session_state[count_key] = 1

    c_add, c_rem = st.columns([1, 1])
    if c_add.button(f"+ Add {prefix} Rule", key=f"{prefix}_add"):
        st.session_state[count_key] += 1
    if c_rem.button(f"- Remove {prefix} Rule", key=f"{prefix}_rem") and st.session_state[count_key] > 0:
        st.session_state[count_key] -= 1

    operand_keys = [k for k, _ in AVAILABLE_OPERANDS]
    operand_labels = dict(AVAILABLE_OPERANDS)
    tf_options = ["Current", "m15", "m30", "h1", "h4", "d1"]
    rules: list[dict] = []

    for idx in range(st.session_state[count_key]):
        rc1, rc2, rc3, rc4 = st.columns([1.2, 2.2, 1.4, 2.0])
        tf = rc1.selectbox("TF", tf_options, index=0, key=f"{prefix}_tf_{idx}")
        left_idx = operand_keys.index(default_left) if default_left in operand_keys else 0
        left = rc2.selectbox(
            "Left",
            operand_keys,
            index=left_idx,
            format_func=lambda k: operand_labels.get(k, k),
            key=f"{prefix}_l_{idx}",
        )
        op_idx = AVAILABLE_OPERATORS.index(default_op) if default_op in AVAILABLE_OPERATORS else 0
        op = rc3.selectbox("Op", AVAILABLE_OPERATORS, index=op_idx, key=f"{prefix}_op_{idx}")
        right = rc4.text_input(
            "Right (indicator or number)",
            value=default_right if op not in ("is_true", "is_false") else "",
            key=f"{prefix}_r_{idx}",
            disabled=op in ("is_true", "is_false"),
        )
        rules.append({"timeframe": None if tf == "Current" else tf, "left": left, "operator": op, "right": right})
    return rules


def render_visual_strategy_builder(
    db: DatabaseManager,
    registry: InstrumentRegistry,
) -> None:
    """Render Method B: Interactive Visual Strategy Builder."""
    st.title("Visual Strategy Builder")
    st.caption(
        "Build AND/OR rule strategies with indicators, candlestick patterns, PDH/PDL, PWH/PWL, "
        "sessions, BOS/CHOCH, FVG, Order Blocks, S/R, and multi-timeframe confirmation."
    )

    c1, c2, c3 = st.columns(3)
    name = c1.text_input("Strategy Name", value="Visual Gold Liquidity & EMA", key="vb_name")
    symbol = c2.selectbox("Instrument", registry.list_symbols(), index=0, key="vb_sym")
    timeframe = c3.selectbox("Primary Timeframe", SUPPORTED_TIMEFRAMES, index=2, format_func=str.upper, key="vb_tf")

    with st.expander("Entry Conditions (AND / OR)", expanded=True):
        tab_l, tab_s = st.tabs(["Long Entry Rules", "Short Entry Rules"])
        with tab_l:
            long_logic = st.radio("Long Logic", ["AND", "OR"], horizontal=True, key="vb_llogic")
            long_rules = _rule_editor("Long", "close", ">", "ema_50")
        with tab_s:
            short_logic = st.radio("Short Logic", ["AND", "OR"], horizontal=True, key="vb_slogic")
            short_rules = _rule_editor("Short", "close", "<", "ema_50")

    with st.expander("Optional Signal Exit Conditions", expanded=False):
        use_exit = st.checkbox("Enable custom exit conditions", value=False, key="vb_use_ex")
        long_ex_rules = _rule_editor("LongExit", "rsi", ">", "75") if use_exit else []
        short_ex_rules = _rule_editor("ShortExit", "rsi", "<", "25") if use_exit else []

    with st.expander("Stop Loss, Take Profit, Order Type & Risk Rules", expanded=True):
        p1, p2, p3, p4 = st.columns(4)
        order_type = p1.selectbox("Order Type", ["market", "limit", "stop"], index=0, key="vb_ot")
        offset_p = p2.number_input("Limit/Stop Offset (pips)", 0.0, 500.0, 0.0, 1.0, key="vb_off")
        sl_mode = p3.selectbox("SL Mode", ["atr_multiple", "fixed_pips", "swing", "sweep_extreme"], index=0, key="vb_slm")
        sl_val = p4.number_input("SL Value", 0.1, 1000.0, 1.5, 0.5, key="vb_slv")

        p5, p6, p7, p8 = st.columns(4)
        tp_mode = p5.selectbox("TP Mode", ["rr_multiple", "fixed_pips", "atr_multiple", "none"], index=0, key="vb_tpm")
        tp_val = p6.number_input("TP Value", 0.1, 1000.0, 2.5, 0.5, key="vb_tpv")
        risk_mode = p7.selectbox("Risk Mode", ["percent", "fixed_usd", "fixed_lots"], index=0, key="vb_rm")
        risk_val = p8.number_input("Risk Value", 0.01, 100000.0, 1.0, 0.25, key="vb_rv")

        r1, r2, r3, r4 = st.columns(4)
        sessions = r1.multiselect("Allowed Sessions (empty=all)", ["London", "New York", "London-NY Overlap", "Tokyo", "Sydney"], key="vb_sess")
        max_day = int(r2.number_input("Max Trades / Day", 1, 50, 5, 1, key="vb_md"))
        max_pos = int(r3.number_input("Max Open Positions", 1, 10, 1, 1, key="vb_mp"))
        be_r = r4.number_input("Break-Even R (0=off)", 0.0, 10.0, 0.0, 0.5, key="vb_be")

    try:
        spec = build_visual_strategy_spec(
            name=name,
            symbol=symbol,
            timeframe=timeframe,
            long_rules=long_rules,
            short_rules=short_rules,
            long_logic=long_logic,
            short_logic=short_logic,
            long_exit_rules=long_ex_rules,
            short_exit_rules=short_ex_rules,
            order_type=order_type,
            order_offset_pips=offset_p,
            sl_mode=sl_mode,
            sl_value=sl_val,
            tp_mode=tp_mode,
            tp_value=tp_val,
            risk_mode=risk_mode,
            risk_value=risk_val,
            allowed_sessions=tuple(sessions),
            max_trades_per_day=max_day,
            max_open_positions=max_pos,
            breakeven_r=be_r if be_r > 0 else None,
        )
        st.subheader("Readable Strategy Explanation")
        st.markdown(explain_strategy_human(spec))

        if st.button("Save Visual Strategy to Library", type="primary", width="stretch", key="vb_save"):
            ver = db.save_strategy(spec, notes="Created in Visual Strategy Builder")
            st.success(
                f"Saved `{spec.name}` (ID `{spec.strategy_id}`, v{ver}). "
                "Select it inside **Backtesting Workspace** to run!"
            )
    except Exception as exc:
        st.error(f"Strategy validation error: {exc}")
