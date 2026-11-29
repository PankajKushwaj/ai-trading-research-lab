from __future__ import annotations

import streamlit as st

from src.core.calculator_engine import calculate_position_size
from src.core.instrument_specs import InstrumentRegistry


def render_risk_management(registry: InstrumentRegistry) -> None:
    """Render interactive position sizing & risk guardrail verifier (Phase 3 core)."""
    st.title("Risk Management")
    st.caption(
        "Powered by the shared financial calculation layer (`calculator_engine` + `instrument_specs`). "
        "Full 66-calculator suite expands here and in Trading Calculators during Phase 4."
    )

    c1, c2, c3, c4 = st.columns(4)
    symbol = c1.selectbox("Instrument", registry.list_symbols(), index=0)
    profile = c2.selectbox("Broker Profile", registry.list_broker_profiles(), index=0)
    spec = registry.get(symbol, broker_profile=profile)

    acct_equity = c3.number_input("Account Equity (USD)", min_value=100.0, value=10000.0, step=500.0)
    risk_mode = c4.selectbox("Risk Mode", ["percent", "fixed_usd"], index=0)

    c5, c6, c7, c8 = st.columns(4)
    default_entry = 2650.0 if symbol == "XAUUSD" else (150.0 if symbol == "USDJPY" else 1.10)
    default_sl = default_entry - spec.pips_to_price_diff(25.0)
    risk_val = c5.number_input("Risk (% or USD)", min_value=0.05, value=1.0 if risk_mode == "percent" else 100.0, step=0.25)
    entry_px = c6.number_input("Entry Price", min_value=0.0001, value=float(default_entry), format=f"%.{spec.price_decimals}f")
    sl_px = c7.number_input("Stop Loss Price", min_value=0.0001, value=float(default_sl), format=f"%.{spec.price_decimals}f")
    leverage = c8.number_input("Account Leverage", min_value=1, max_value=1000, value=int(spec.default_leverage), step=10)

    if abs(entry_px - sl_px) <= 0:
        st.error("Entry Price and Stop Loss Price cannot be identical.")
        return

    res = calculate_position_size(
        spec=spec,
        account_equity=float(acct_equity),
        entry_price=float(entry_px),
        stop_loss=float(sl_px),
        risk_mode=risk_mode,
        risk_value=float(risk_val),
        leverage=int(leverage),
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Position Size", f"{res.lots:.2f} lots", f"Raw {res.raw_lots:.4f}")
    m2.metric("Actual Risk", f"${res.actual_risk_amount:,.2f}", f"{res.risk_pct_of_equity:.2f}%")
    m3.metric("Stop Distance", f"{res.stop_distance_pips:.1f} pips", f"Δ {res.stop_distance_price:.{spec.price_decimals}f}")
    m4.metric("Pip Value / Lot", f"${res.pip_value_per_lot:,.2f}")
    m5.metric("Required Margin", f"${res.required_margin:,.2f}")

    for w in res.warnings:
        st.warning(w)
    st.info(spec.pip_definition_note)
