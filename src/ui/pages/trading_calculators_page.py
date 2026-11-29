from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import THEME
from src.core.calculators import CalcResult
from src.core.calculators.advanced_calcs import (
    monte_carlo_simulator,
    portfolio_correlation_matrix_calc,
    position_sizing_comparison,
    risk_of_ruin_simulation,
)
from src.core.calculators.market_calcs import (
    atr_stop_loss_calc,
    commission_calc,
    currency_conversion_calc,
    forex_pip_calc,
    leverage_calc,
    margin_calc,
    session_time_converter_calc,
    spread_cost_calc,
    swap_calc,
    trading_cost_calc,
    volatility_calc,
    xauusd_point_tick_calc,
)
from src.core.calculators.performance_calcs import (
    average_rr_calc,
    cagr_and_equity_growth_calc,
    max_consecutive_wins_losses_calc,
    profit_factor_calc,
    recovery_factor_calc,
    required_win_rate_calc,
    sharpe_sortino_calc,
    trade_expectancy_calc,
    win_rate_calc,
)
from src.core.calculators.prop_firm_calcs import (
    consistency_rule_calc,
    daily_drawdown_calc,
    max_prop_lot_size_calc,
    overall_drawdown_calc,
    payout_and_split_calc,
    profit_target_and_progress_calc,
    remaining_loss_allowance_calc,
)
from src.core.calculators.risk_calcs import (
    compounding_calc,
    consecutive_loss_calc,
    correlation_adjusted_exposure_calc,
    daily_loss_calc,
    max_drawdown_calc,
    max_open_exposure_calc,
    monetary_risk_calc,
    optimal_risk_comparison_calc,
    recovery_after_drawdown_calc,
    risk_of_ruin_calc,
    risk_percentage_calc,
)
from src.core.calculators.trade_planning import (
    average_entry_price_calc,
    breakeven_calc,
    partial_profit_calc,
    pip_distance_calc,
    pip_value_calc,
    position_size_calc,
    profit_loss_calc,
    risk_to_reward_calc,
    stop_loss_calc,
    take_profit_calc,
    trailing_stop_calc,
)
from src.core.instrument_specs import InstrumentRegistry, InstrumentSpec
from src.data.data_manager import DataManager


def _render_result(res: CalcResult) -> None:
    st.metric(res.name, f"{res.primary_value} {res.unit}")
    st.caption(f"**Formula:** `{res.formula}`")
    for step in res.steps:
        st.markdown(f"- {step}")
    for w in res.warnings:
        st.warning(w)


def _safe_calc(fn) -> None:
    try:
        res = fn()
        _render_result(res)
    except Exception as exc:
        st.error(f"Input validation: {exc}")


def _default_fx_rates() -> dict[str, float]:
    return {
        "EURUSD": 1.0800,
        "GBPUSD": 1.2700,
        "USDJPY": 152.00,
        "USDCHF": 0.8800,
        "USDCAD": 1.3900,
        "AUDUSD": 0.6500,
        "NZDUSD": 0.5900,
    }


def _render_trade_planning_tab(spec: InstrumentSpec, acct_ccy: str, fx_rates: dict[str, float]) -> None:
    st.subheader("A. Trade Planning Calculators (12)")
    calc_choice = st.selectbox(
        "Select Trade Planning Calculator",
        [
            "Position & Lot Size (2 & 3)",
            "Risk-to-Reward (1)",
            "Pip Value & Pip Distance (4 & 5)",
            "Profit & Loss (6)",
            "Stop Loss & Take Profit Price Solver (7 & 8)",
            "True Break-Even & Trailing Stop (9 & 10)",
            "Partial Profit & Average Entry Price (11 & 12)",
        ],
    )
    def_px = 2650.0 if spec.symbol == "XAUUSD" else (152.0 if spec.symbol == "USDJPY" else 1.08)
    fmt = f"%.{spec.price_decimals}f"

    if calc_choice == "Position & Lot Size (2 & 3)":
        c1, c2, c3, c4 = st.columns(4)
        eq = c1.number_input("Account Equity", 100.0, 10_000_000.0, 10000.0, 500.0, key="tp_eq")
        rmode = c2.selectbox("Risk Mode", ["percent", "fixed_usd"], key="tp_rm")
        rval = c3.number_input("Risk (% or $)", 0.01, 1_000_000.0, 1.0 if rmode == "percent" else 100.0, 0.25, key="tp_rv")
        lev = c4.number_input("Leverage", 1, 1000, int(spec.default_leverage), 10, key="tp_lev")
        c5, c6 = st.columns(2)
        ent = c5.number_input("Entry Price", 0.0001, 100000.0, def_px, format=fmt, key="tp_ent")
        sl = c6.number_input("Stop Loss Price", 0.0001, 100000.0, def_px - spec.pips_to_price_diff(25.0), format=fmt, key="tp_sl")
        _safe_calc(lambda: position_size_calc(spec, eq, ent, sl, rmode, rval, int(lev), acct_ccy, fx_rates))

    elif calc_choice == "Risk-to-Reward (1)":
        c1, c2, c3, c4 = st.columns(4)
        d = c1.selectbox("Direction", ["long", "short"], key="rr_dir")
        ent = c2.number_input("Entry", 0.0001, 100000.0, def_px, format=fmt, key="rr_ent")
        sl = c3.number_input("Stop Loss", 0.0001, 100000.0, def_px - spec.pips_to_price_diff(20.0) if d == "long" else def_px + spec.pips_to_price_diff(20.0), format=fmt, key="rr_sl")
        tp = c4.number_input("Take Profit", 0.0001, 100000.0, def_px + spec.pips_to_price_diff(60.0) if d == "long" else def_px - spec.pips_to_price_diff(60.0), format=fmt, key="rr_tp")
        _safe_calc(lambda: risk_to_reward_calc(spec, d, ent, sl, tp))

    elif calc_choice == "Pip Value & Pip Distance (4 & 5)":
        c1, c2, c3 = st.columns(3)
        lots = c1.number_input("Lots", 0.01, 500.0, 1.0, 0.1, key="pv_lots")
        pa = c2.number_input("Price A", 0.0001, 100000.0, def_px, format=fmt, key="pv_a")
        pb = c3.number_input("Price B", 0.0001, 100000.0, def_px + spec.pips_to_price_diff(25.0), format=fmt, key="pv_b")
        col_l, col_r = st.columns(2)
        with col_l:
            _safe_calc(lambda: pip_value_calc(spec, lots, pa, acct_ccy, fx_rates))
        with col_r:
            _safe_calc(lambda: pip_distance_calc(spec, pa, pb))

    elif calc_choice == "Profit & Loss (6)":
        c1, c2, c3, c4 = st.columns(4)
        d = c1.selectbox("Direction", ["long", "short"], key="pnl_dir")
        lots = c2.number_input("Lots", 0.01, 500.0, 0.50, 0.05, key="pnl_lots")
        ent = c3.number_input("Entry", 0.0001, 100000.0, def_px, format=fmt, key="pnl_ent")
        ex = c4.number_input("Exit", 0.0001, 100000.0, def_px + spec.pips_to_price_diff(40.0), format=fmt, key="pnl_ex")
        c5, c6 = st.columns(2)
        comm = c5.number_input("Commission ($)", 0.0, 10000.0, float(spec.default_commission_per_lot * lots), 0.5, key="pnl_comm")
        swap = c6.number_input("Swap ($)", -5000.0, 5000.0, 0.0, 0.5, key="pnl_swap")
        _safe_calc(lambda: profit_loss_calc(spec, d, ent, ex, lots, comm, swap, spec.default_spread_pips, acct_ccy, fx_rates))

    elif calc_choice == "Stop Loss & Take Profit Price Solver (7 & 8)":
        c1, c2, c3, c4, c5 = st.columns(5)
        d = c1.selectbox("Direction", ["long", "short"], key="sltp_dir")
        ent = c2.number_input("Entry", 0.0001, 100000.0, def_px, format=fmt, key="sltp_ent")
        lots = c3.number_input("Lots", 0.01, 500.0, 0.50, 0.05, key="sltp_lots")
        risk_amt = c4.number_input("Risk Budget", 1.0, 1_000_000.0, 100.0, 10.0, key="sltp_r")
        tp_amt = c5.number_input("Target Profit", 1.0, 1_000_000.0, 300.0, 25.0, key="sltp_t")
        col_l, col_r = st.columns(2)
        with col_l:
            _safe_calc(lambda: stop_loss_calc(spec, d, ent, lots, risk_amt, acct_ccy, fx_rates))
        with col_r:
            _safe_calc(lambda: take_profit_calc(spec, d, ent, lots, tp_amt, acct_ccy, fx_rates))

    elif calc_choice == "True Break-Even & Trailing Stop (9 & 10)":
        c1, c2, c3, c4 = st.columns(4)
        d = c1.selectbox("Direction", ["long", "short"], key="be_dir")
        ent = c2.number_input("Entry", 0.0001, 100000.0, def_px, format=fmt, key="be_ent")
        lots = c3.number_input("Lots", 0.01, 500.0, 1.0, 0.1, key="be_lots")
        comm_l = c4.number_input("Comm/Lot", 0.0, 100.0, float(spec.default_commission_per_lot), 0.5, key="be_comm")
        c5, c6, c7 = st.columns(3)
        fav = c5.number_input("Current Best Price", 0.0001, 100000.0, def_px + spec.pips_to_price_diff(45.0), format=fmt, key="ts_fav")
        t_dist = c6.number_input("Trailing Dist (pips)", 1.0, 10000.0, 20.0, 1.0, key="ts_dist")
        cur_sl = c7.number_input("Current SL", 0.0001, 100000.0, def_px - spec.pips_to_price_diff(20.0), format=fmt, key="ts_cur")
        col_l, col_r = st.columns(2)
        with col_l:
            _safe_calc(lambda: breakeven_calc(spec, d, ent, lots, comm_l, spec.default_spread_pips, 0.0, acct_ccy, fx_rates))
        with col_r:
            _safe_calc(lambda: trailing_stop_calc(spec, d, ent, fav, t_dist, cur_sl))

    else:
        c1, c2, c3, c4 = st.columns(4)
        d = c1.selectbox("Direction", ["long", "short"], key="pp_dir")
        ent = c2.number_input("Entry", 0.0001, 100000.0, def_px, format=fmt, key="pp_ent")
        sl = c3.number_input("SL", 0.0001, 100000.0, def_px - spec.pips_to_price_diff(20.0), format=fmt, key="pp_sl")
        lots = c4.number_input("Total Lots", 0.02, 500.0, 1.0, 0.1, key="pp_lots")
        c5, c6, c7 = st.columns(3)
        pct = c5.number_input("Partial Close %", 1.0, 99.0, 50.0, 5.0, key="pp_pct")
        px1 = c6.number_input("Partial Exit", 0.0001, 100000.0, def_px + spec.pips_to_price_diff(20.0), format=fmt, key="pp_px1")
        px2 = c7.number_input("Runner Exit", 0.0001, 100000.0, def_px + spec.pips_to_price_diff(60.0), format=fmt, key="pp_px2")
        col_l, col_r = st.columns(2)
        with col_l:
            _safe_calc(lambda: partial_profit_calc(spec, d, ent, sl, lots, pct, px1, px2, spec.default_commission_per_lot, acct_ccy, fx_rates))
        with col_r:
            avg_text = st.text_input("Avg Entry Legs (price:lots, ...)", value=f"{def_px}:0.5, {def_px - spec.pips_to_price_diff(10):.{spec.price_decimals}f}:0.5")
            try:
                legs = [(float(p.split(":")[0]), float(p.split(":")[1])) for p in avg_text.split(",") if ":" in p]
                _render_result(average_entry_price_calc(spec, legs))
            except Exception as exc:
                st.error(f"Leg parse error: {exc}")


def _render_risk_tab(registry: InstrumentRegistry) -> None:
    st.subheader("B. Risk Management Calculators (12)")
    choice = st.selectbox(
        "Select Risk Calculator",
        [
            "Risk % & Monetary Risk (1 & 2)",
            "Daily Loss & Max Drawdown (3 & 4)",
            "Recovery After Drawdown & Consecutive Losses (5 & 6)",
            "Risk of Ruin & Optimal Kelly Comparison (7 & 12)",
            "Compounding Growth (8)",
            "Portfolio Exposure & Correlation-Adjusted Risk (9, 10 & 11)",
        ],
    )
    if choice == "Risk % & Monetary Risk (1 & 2)":
        c1, c2, c3 = st.columns(3)
        eq = c1.number_input("Equity ($)", 100.0, 10_000_000.0, 10000.0, 500.0, key="rk_eq")
        usd = c2.number_input("Monetary Risk ($)", 0.0, 1_000_000.0, 150.0, 25.0, key="rk_usd")
        pct = c3.number_input("Target Risk (%)", 0.0, 100.0, 1.0, 0.25, key="rk_pct")
        col1, col2 = st.columns(2)
        with col1:
            _safe_calc(lambda: risk_percentage_calc(eq, usd))
        with col2:
            _safe_calc(lambda: monetary_risk_calc(eq, pct))

    elif choice == "Daily Loss & Max Drawdown (3 & 4)":
        c1, c2, c3, c4 = st.columns(4)
        ds = c1.number_input("Day Start Equity", 100.0, 10_000_000.0, 10000.0, 500.0, key="dl_ds")
        lim = c2.number_input("Max Daily Loss %", 0.5, 50.0, 5.0, 0.5, key="dl_lim")
        real = c3.number_input("Realized Today ($)", -100000.0, 100000.0, -150.0, 50.0, key="dl_r")
        flt = c4.number_input("Floating PnL ($)", -100000.0, 100000.0, -50.0, 25.0, key="dl_f")
        eq_txt = st.text_input("Equity Curve Points (comma-separated)", value="10000,10300,9900,9750,10400")
        col1, col2 = st.columns(2)
        with col1:
            _safe_calc(lambda: daily_loss_calc(ds, lim, real, flt))
        with col2:
            _safe_calc(lambda: max_drawdown_calc([float(x.strip()) for x in eq_txt.split(",") if x.strip()]))

    elif choice == "Recovery After Drawdown & Consecutive Losses (5 & 6)":
        c1, c2, c3, c4, c5 = st.columns(5)
        dd = c1.number_input("Drawdown %", 0.0, 99.0, 20.0, 5.0, key="rec_dd")
        eq = c2.number_input("Start Equity", 100.0, 10_000_000.0, 10000.0, 500.0, key="cl_eq")
        rp = c3.number_input("Risk/Trade %", 0.1, 25.0, 1.0, 0.25, key="cl_rp")
        n_loss = int(c4.number_input("Streak Length", 1, 50, 8, 1, key="cl_n"))
        wr = c5.number_input("Win Rate %", 5.0, 95.0, 45.0, 5.0, key="cl_wr")
        col1, col2 = st.columns(2)
        with col1:
            _safe_calc(lambda: recovery_after_drawdown_calc(dd))
        with col2:
            _safe_calc(lambda: consecutive_loss_calc(eq, rp, n_loss, wr, 100, True))

    elif choice == "Risk of Ruin & Optimal Kelly Comparison (7 & 12)":
        c1, c2, c3, c4 = st.columns(4)
        wr = c1.number_input("Win Rate %", 1.0, 99.0, 45.0, 2.5, key="ror_wr")
        rr = c2.number_input("Average RR", 0.2, 20.0, 2.0, 0.25, key="ror_rr")
        rp = c3.number_input("Risk/Trade %", 0.1, 25.0, 1.0, 0.25, key="ror_rp")
        ruin = c4.number_input("Ruin Threshold DD %", 5.0, 99.0, 25.0, 5.0, key="ror_dd")
        col1, col2 = st.columns(2)
        with col1:
            _safe_calc(lambda: risk_of_ruin_calc(wr, rr, rp, ruin))
        with col2:
            res_opt = optimal_risk_comparison_calc(wr, rr)
            _render_result(res_opt)
            st.dataframe(pd.DataFrame(res_opt.details["comparison"]), width="stretch", hide_index=True)

    elif choice == "Compounding Growth (8)":
        c1, c2, c3, c4 = st.columns(4)
        cap = c1.number_input("Initial Capital ($)", 100.0, 10_000_000.0, 10000.0, 500.0, key="cmp_cap")
        ret = c2.number_input("Monthly Return %", -50.0, 100.0, 4.0, 0.5, key="cmp_ret")
        mos = int(c3.number_input("Months", 1, 240, 24, 3, key="cmp_m"))
        add = c4.number_input("Monthly Contribution ($)", 0.0, 100_000.0, 0.0, 100.0, key="cmp_add")
        _safe_calc(lambda: compounding_calc(cap, ret, mos, add))

    else:
        c1, c2, c3 = st.columns(3)
        eq = c1.number_input("Equity ($)", 100.0, 10_000_000.0, 10000.0, 500.0, key="pe_eq")
        r1 = c2.number_input("Pos 1 Risk EURUSD ($)", 0.0, 100000.0, 100.0, 25.0, key="pe_r1")
        r2 = c3.number_input("Pos 2 Risk GBPUSD ($)", 0.0, 100000.0, 100.0, 25.0, key="pe_r2")
        corr = st.slider("Pairwise Correlation (ρ)", -1.0, 1.0, 0.85, 0.05, key="pe_corr")
        specs_map = {s: registry.get(s) for s in ("EURUSD", "GBPUSD")}
        positions = [
            {"symbol": "EURUSD", "lots": 0.5, "entry_price": 1.0800, "stop_loss": 1.0780},
            {"symbol": "GBPUSD", "lots": 0.5, "entry_price": 1.2700, "stop_loss": 1.2680},
        ]
        col1, col2 = st.columns(2)
        with col1:
            _safe_calc(lambda: max_open_exposure_calc(eq, positions, specs_map))
        with col2:
            _safe_calc(lambda: correlation_adjusted_exposure_calc([r1, r2], [[1.0, corr], [corr, 1.0]], eq))


def _render_prop_firm_tab(spec: InstrumentSpec, acct_ccy: str, fx_rates: dict[str, float]) -> None:
    st.subheader("C. Prop Firm Calculators (12)")
    c1, c2, c3, c4 = st.columns(4)
    init_bal = c1.number_input("Initial Challenge Balance ($)", 1000.0, 2_000_000.0, 100_000.0, 5000.0, key="pf_init")
    cur_eq = c2.number_input("Current Equity ($)", 100.0, 5_000_000.0, 102_500.0, 500.0, key="pf_eq")
    day_bal = c3.number_input("Day Start Balance ($)", 100.0, 5_000_000.0, 103_000.0, 500.0, key="pf_db")
    peak_eq = c4.number_input("Peak Equity ($)", 100.0, 5_000_000.0, 103_500.0, 500.0, key="pf_pk")

    c5, c6, c7, c8 = st.columns(4)
    daily_lim = c5.number_input("Daily DD Limit %", 0.5, 20.0, 5.0, 0.5, key="pf_dl")
    overall_lim = c6.number_input("Overall DD Limit %", 1.0, 30.0, 10.0, 0.5, key="pf_ol")
    trailing = c7.checkbox("Trailing Overall DD", value=False, key="pf_tr")
    target_pct = c8.number_input("Profit Target %", 1.0, 50.0, 8.0, 1.0, key="pf_tp")

    res_daily = daily_drawdown_calc(day_bal, day_bal, daily_lim, cur_eq)
    res_overall = overall_drawdown_calc(init_bal, overall_lim, cur_eq, peak_eq, trailing=trailing)
    res_rem = remaining_loss_allowance_calc(res_daily.details["remaining_usd"], res_overall.details["remaining_usd"])
    res_prog = profit_target_and_progress_calc(init_bal, target_pct, cur_eq, remaining_trading_days=10)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        _render_result(res_daily)
    with col2:
        _render_result(res_overall)
    with col3:
        _render_result(res_rem)
    with col4:
        _render_result(res_prog)

    st.divider()
    c9, c10, c11, c12 = st.columns(4)
    days_txt = c9.text_input("Daily PnLs (Consistency)", value="1200, 800, 500", key="pf_days")
    cons_lim = c10.number_input("Consistency Cap %", 10.0, 100.0, 30.0, 5.0, key="pf_cons")
    split = c11.number_input("Profit Split %", 50.0, 100.0, 80.0, 5.0, key="pf_sp")
    sl_pips = c12.number_input("Trade SL (pips) for Max Lots", 1.0, 500.0, 25.0, 5.0, key="pf_slp")

    col5, col6, col7 = st.columns(3)
    with col5:
        _safe_calc(lambda: consistency_rule_calc([float(x.strip()) for x in days_txt.split(",") if x.strip()], cons_lim))
    with col6:
        gross_p = max(0.0, cur_eq - init_bal)
        _safe_calc(lambda: payout_and_split_calc(gross_p, split))
    with col7:
        def_px = 2650.0 if spec.symbol == "XAUUSD" else (152.0 if spec.symbol == "USDJPY" else 1.08)
        _safe_calc(lambda: max_prop_lot_size_calc(spec, max(1.0, res_rem.details["binding_allowance"]), sl_pips, cur_eq, def_px, 30, 0.5, acct_ccy, fx_rates))


def _render_performance_tab() -> None:
    st.subheader("D. Performance Calculators (12)")
    c1, c2, c3, c4 = st.columns(4)
    wins = int(c1.number_input("Winning Trades", 0, 100_000, 45, 1, key="pm_w"))
    total = int(c2.number_input("Total Trades", 1, 100_000, 100, 1, key="pm_t"))
    avg_w = c3.number_input("Average Win ($)", 0.0, 1_000_000.0, 240.0, 10.0, key="pm_aw")
    avg_l = c4.number_input("Average Loss ($)", 1.0, 1_000_000.0, 100.0, 10.0, key="pm_al")

    wr_res = win_rate_calc(min(wins, total), total)
    rr_res = average_rr_calc(avg_w, avg_l)
    exp_res = trade_expectancy_calc(wr_res.details["win_rate_pct"], avg_w, avg_l)
    pf_res = profit_factor_calc(wins * avg_w, max(1.0, (total - wins) * avg_l))
    req_res = required_win_rate_calc(max(0.01, rr_res.details["average_rr"]))

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        _render_result(wr_res)
    with col2:
        _render_result(rr_res)
    with col3:
        _render_result(exp_res)
    with col4:
        _render_result(pf_res)
    with col5:
        _render_result(req_res)

    st.divider()
    c5, c6, c7, c8 = st.columns(4)
    rets_txt = c5.text_input("Period Returns % (Sharpe/Sortino)", value="1.2, -0.5, 0.8, 1.5, -0.9, 0.6", key="pm_r")
    pnls_txt = c6.text_input("Trade PnLs (Streaks)", value="200, -100, -100, 300, 250, -100", key="pm_p")
    init_cap = c7.number_input("Initial Capital", 100.0, 10_000_000.0, 10000.0, 500.0, key="pm_ic")
    fin_cap = c8.number_input("Final Capital", 100.0, 50_000_000.0, 14500.0, 500.0, key="pm_fc")
    c9, c10 = st.columns(2)
    yrs = c9.number_input("Duration (Years)", 0.1, 50.0, 2.0, 0.5, key="pm_yr")
    max_dd = c10.number_input("Max Drawdown ($)", 1.0, 10_000_000.0, 800.0, 100.0, key="pm_dd")

    col6, col7, col8, col9 = st.columns(4)
    with col6:
        _safe_calc(lambda: sharpe_sortino_calc([float(x.strip()) for x in rets_txt.split(",") if x.strip()]))
    with col7:
        _safe_calc(lambda: recovery_factor_calc(fin_cap - init_cap, max_dd))
    with col8:
        _safe_calc(lambda: max_consecutive_wins_losses_calc([float(x.strip()) for x in pnls_txt.split(",") if x.strip()]))
    with col9:
        _safe_calc(lambda: cagr_and_equity_growth_calc(init_cap, fin_cap, yrs))


def _render_market_tab(spec: InstrumentSpec, acct_ccy: str, fx_rates: dict[str, float]) -> None:
    st.subheader("E. Market Calculators (12)")
    def_px = 2650.0 if spec.symbol == "XAUUSD" else (152.0 if spec.symbol == "USDJPY" else 1.08)
    c1, c2, c3, c4 = st.columns(4)
    lots = c1.number_input("Lots", 0.01, 500.0, 1.0, 0.1, key="mk_lots")
    px = c2.number_input("Current Price", 0.0001, 100000.0, def_px, format=f"%.{spec.price_decimals}f", key="mk_px")
    lev = int(c3.number_input("Leverage", 1, 1000, int(spec.default_leverage), 10, key="mk_lev"))
    spread = c4.number_input("Spread (pips)", 0.0, 100.0, float(spec.default_spread_pips), 0.1, key="mk_sp")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        _safe_calc(lambda: forex_pip_calc(spec, px, px + spec.pips_to_price_diff(10.0), lots, acct_ccy, fx_rates))
    with col2:
        _safe_calc(lambda: xauusd_point_tick_calc(spec, 1.0 if spec.symbol == "XAUUSD" else spec.pip_size * 10, lots, acct_ccy, fx_rates))
    with col3:
        _safe_calc(lambda: spread_cost_calc(spec, spread, lots, px, acct_ccy, fx_rates))
    with col4:
        _safe_calc(lambda: commission_calc(spec.default_commission_per_lot, lots, acct_ccy))

    st.divider()
    c5, c6, c7, c8 = st.columns(4)
    swap_pts = c5.number_input("Swap Points/Night", -500.0, 500.0, -3.5, 0.5, key="mk_swp")
    nights = int(c6.number_input("Nights Held", 0, 365, 5, 1, key="mk_ngt"))
    atr_v = c7.number_input("ATR Value (price)", 0.00001, 1000.0, spec.pips_to_price_diff(15.0), format=f"%.{spec.price_decimals}f", key="mk_atr")
    dt_str = c8.text_input("Session Time (ISO UTC)", value="2026-11-30T13:30:00", key="mk_dt")

    col5, col6, col7, col8 = st.columns(4)
    with col5:
        _safe_calc(lambda: swap_calc(spec, lots, swap_pts, nights, True, px, acct_ccy, fx_rates))
    with col6:
        m_res = margin_calc(spec, lots, px, lev, acct_ccy, fx_rates)
        _render_result(m_res)
    with col7:
        _safe_calc(lambda: atr_stop_loss_calc(spec, "long", px, atr_v, 1.5))
    with col8:
        _safe_calc(lambda: session_time_converter_calc(dt_str, "UTC"))

    st.divider()
    c9, c10, c11 = st.columns(3)
    conv_amt = c9.number_input("Convert Amount", 0.0, 10_000_000.0, 1000.0, 100.0, key="mk_ca")
    from_ccy = c10.selectbox("From Currency", ["USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD"], index=0, key="mk_fc")
    to_ccy = c11.selectbox("To Currency", ["EUR", "USD", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD"], index=0, key="mk_tc")
    col9, col10, col11 = st.columns(3)
    with col9:
        _safe_calc(lambda: currency_conversion_calc(conv_amt, from_ccy, to_ccy, fx_rates))
    with col10:
        _safe_calc(lambda: leverage_calc(10_000.0, m_res.details["notional"]))
    with col11:
        _safe_calc(lambda: trading_cost_calc(spec, lots, spread, spec.default_commission_per_lot, 0.2, 0.0, px, acct_ccy, fx_rates))

    closes_txt = st.text_input("Recent Closes (Volatility)", value="2640, 2652, 2648, 2665, 2670, 2661, 2680", key="mk_vol")
    _safe_calc(lambda: volatility_calc(spec, [float(x.strip()) for x in closes_txt.split(",") if x.strip()]))


def _render_advanced_tab(data_mgr: DataManager) -> None:
    st.subheader("F. Advanced Calculators (6)")
    c1, c2, c3, c4 = st.columns(4)
    r_txt = c1.text_input("Historical R-Multiples", value="-1, -1, 2.5, -1, 3.0, 1.5, -1, 2.0, -1, 3.0", key="adv_r")
    wr = c2.number_input("Win Rate %", 5.0, 95.0, 45.0, 2.5, key="adv_wr")
    rr = c3.number_input("Avg RR", 0.2, 15.0, 2.2, 0.2, key="adv_rr")
    risk_p = c4.number_input("Risk/Trade %", 0.1, 10.0, 1.0, 0.25, key="adv_rp")

    r_list = [float(x.strip()) for x in r_txt.split(",") if x.strip()]
    mc_res = monte_carlo_simulator(r_list, 10_000.0, risk_p, n_trades=100, n_simulations=1000, ruin_dd_pct=20.0, seed=42)
    ror_sim = risk_of_ruin_simulation(wr, rr, risk_p, target_gain_pct=10.0, ruin_dd_pct=10.0, n_simulations=1000, seed=42)
    ps_comp = position_sizing_comparison(r_list, 10_000.0, risk_p, 100.0, wr, rr)

    col1, col2, col3 = st.columns(3)
    with col1:
        _render_result(mc_res)
    with col2:
        _render_result(ror_sim)
    with col3:
        _render_result(ps_comp)

    fig = go.Figure()
    for path in mc_res.details["sample_paths"]:
        fig.add_trace(go.Scatter(y=path, mode="lines", line=dict(width=1, color=THEME["primary_fuchsia"]), opacity=0.35, showlegend=False))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME["dark_grey"],
        plot_bgcolor=THEME["dark_grey"],
        height=300,
        title="Monte Carlo Sample Equity Paths (100 Trades)",
        xaxis_title="Trade #",
        yaxis_title="Equity ($)",
    )
    st.plotly_chart(fig, width="stretch")

    st.divider()
    st.markdown("**Historical Daily Return Correlation Matrix (Live D1 Data)**")
    datasets = data_mgr.list_datasets()
    d1_syms = [d["symbol"] for d in datasets if d["timeframe"] == "d1"]
    if len(d1_syms) >= 2:
        close_series = {}
        for sym in d1_syms:
            df_d1 = data_mgr.load_candles(sym, "d1", start_utc="2020-01-01")
            if not df_d1.empty:
                s = df_d1.set_index("timestamp")["close"].pct_change().dropna()
                close_series[sym] = s
        aligned = pd.DataFrame(close_series).dropna()
        if len(aligned) >= 10 and aligned.shape[1] >= 2:
            corr_res = portfolio_correlation_matrix_calc(aligned)
            st.caption(corr_res.steps[0])
            st.dataframe(corr_res.details["dataframe"], width="stretch")


def render_trading_calculators(registry: InstrumentRegistry, data_mgr: DataManager) -> None:
    """Render the complete 6-category Trading Calculator Suite."""
    st.title("Trading Calculators")

    hc1, hc2, hc3, hc4 = st.columns(4)
    symbol = hc1.selectbox("Instrument", registry.list_symbols(), index=0, key="calc_sym")
    profile = hc2.selectbox("Broker Profile", registry.list_broker_profiles(), index=0, key="calc_prof")
    base_spec = registry.get(symbol, broker_profile=profile)
    custom_contract = hc3.number_input(
        f"Contract Size ({base_spec.contract_unit})",
        min_value=1.0,
        value=float(base_spec.contract_size),
        step=10.0 if symbol == "XAUUSD" else 10000.0,
        key="calc_cs",
    )
    acct_ccy = hc4.selectbox("Account Currency", ["USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD"], index=0, key="calc_ccy")
    spec = registry.get(symbol, broker_profile=profile, overrides={"contract_size": float(custom_contract)})
    fx_rates = _default_fx_rates()

    st.caption(f"`{spec.symbol}` | `{spec.pip_definition_note}`")

    tabs = st.tabs(
        [
            "A. Trade Planning (12)",
            "B. Risk Management (12)",
            "C. Prop Firm (12)",
            "D. Performance (12)",
            "E. Market (12)",
            "F. Advanced (6)",
        ]
    )
    with tabs[0]:
        _render_trade_planning_tab(spec, acct_ccy, fx_rates)
    with tabs[1]:
        _render_risk_tab(registry)
    with tabs[2]:
        _render_prop_firm_tab(spec, acct_ccy, fx_rates)
    with tabs[3]:
        _render_performance_tab()
    with tabs[4]:
        _render_market_tab(spec, acct_ccy, fx_rates)
    with tabs[5]:
        _render_advanced_tab(data_mgr)
