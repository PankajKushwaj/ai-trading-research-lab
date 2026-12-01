from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import THEME
from src.analytics.chart_visualizer import build_distribution_figures, build_monthly_heatmap
from src.core.database_manager import DatabaseManager
from src.core.instrument_specs import InstrumentRegistry
from src.core.risk_manager import RiskConfig
from src.data.data_manager import DataManager
from src.engine.backtest_engine import BacktestEngine, BacktestResult
from src.engine.execution_engine import ExecutionConfig
from src.strategy.schema import ConditionGroup, ConditionRule, StrategySpec, TradeManagementSpec


def _get_demo_strategies(symbol: str, timeframe: str) -> dict[str, StrategySpec]:
    """Return fresh demo strategies for the Backtesting Workspace (no old presets or custom strategies)."""
    demos: dict[str, StrategySpec] = {}

    demos["Bollinger Bands Breakout (Demo)"] = StrategySpec(
        strategy_id="demo_bb_breakout",
        name="Bollinger Bands Breakout (Demo)",
        version=1,
        creation_method="preset",
        description="Demo breakout strategy: enters long when close crosses above upper Bollinger Band and short below lower band.",
        symbol=symbol,
        timeframe=timeframe,
        strategy_type="declarative",
        long_entry=ConditionGroup(logic="AND", rules=(ConditionRule("close", "cross_above", "bb_upper"),)),
        short_entry=ConditionGroup(logic="AND", rules=(ConditionRule("close", "cross_below", "bb_lower"),)),
        sl_mode="atr_multiple",
        sl_value=1.5,
        tp_mode="rr_multiple",
        tp_value=2.0,
        risk=RiskConfig(risk_mode="percent", risk_value=1.0, max_open_positions=1, max_trades_per_day=5),
    )

    demos["MACD Momentum Crossover (Demo)"] = StrategySpec(
        strategy_id="demo_macd_cross",
        name="MACD Momentum Crossover (Demo)",
        version=1,
        creation_method="preset",
        description="Demo momentum strategy: enters long on MACD crossing above signal line and short on bearish cross.",
        symbol=symbol,
        timeframe=timeframe,
        strategy_type="declarative",
        long_entry=ConditionGroup(logic="AND", rules=(ConditionRule("macd", "cross_above", "macd_signal"),)),
        short_entry=ConditionGroup(logic="AND", rules=(ConditionRule("macd", "cross_below", "macd_signal"),)),
        sl_mode="atr_multiple",
        sl_value=1.5,
        tp_mode="rr_multiple",
        tp_value=2.5,
        risk=RiskConfig(risk_mode="percent", risk_value=1.0, max_open_positions=1, max_trades_per_day=5),
    )

    demos["MACD + RSI Trend Momentum (Demo)"] = StrategySpec(
        strategy_id="demo_macd_rsi",
        name="MACD + RSI Trend Momentum (Demo)",
        version=1,
        creation_method="preset",
        description="Demo trend-momentum strategy: buys when MACD > signal and RSI > 55; shorts when MACD < signal and RSI < 45.",
        symbol=symbol,
        timeframe=timeframe,
        strategy_type="declarative",
        long_entry=ConditionGroup(
            logic="AND",
            rules=(
                ConditionRule("macd", ">", "macd_signal"),
                ConditionRule("rsi", ">", 55.0),
            ),
        ),
        short_entry=ConditionGroup(
            logic="AND",
            rules=(
                ConditionRule("macd", "<", "macd_signal"),
                ConditionRule("rsi", "<", 45.0),
            ),
        ),
        sl_mode="atr_multiple",
        sl_value=1.5,
        tp_mode="rr_multiple",
        tp_value=2.0,
        risk=RiskConfig(risk_mode="percent", risk_value=1.0, max_open_positions=1, max_trades_per_day=5),
    )
    return demos


def _render_equity_charts(result: BacktestResult) -> None:
    eq = result.equity_curve
    if eq.empty:
        return

    fig_eq = go.Figure()
    fig_eq.add_trace(
        go.Scatter(
            x=eq["timestamp"],
            y=eq["equity"],
            mode="lines",
            name="Equity",
            line=dict(color=THEME["primary_fuchsia"], width=2),
        )
    )
    fig_eq.add_trace(
        go.Scatter(
            x=eq["timestamp"],
            y=eq["balance"],
            mode="lines",
            name="Balance",
            line=dict(color=THEME["white"], width=1.2, dash="dot"),
        )
    )
    fig_eq.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME["dark_grey"],
        plot_bgcolor=THEME["dark_grey"],
        height=360,
        title="Equity & Balance Curve",
        yaxis_title="USD",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_eq, width="stretch")

    fig_dd = go.Figure()
    fig_dd.add_trace(
        go.Scatter(
            x=eq["timestamp"],
            y=-eq["drawdown_pct"],
            fill="tozeroy",
            mode="lines",
            name="Drawdown %",
            line=dict(color=THEME["loss_red"], width=1.5),
        )
    )
    fig_dd.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME["dark_grey"],
        plot_bgcolor=THEME["dark_grey"],
        height=240,
        title="Drawdown (%)",
        yaxis_title="%",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_dd, width="stretch")


def render_backtesting_workspace(
    db: DatabaseManager,
    data_mgr: DataManager,
    registry: InstrumentRegistry,
) -> None:
    """Render the interactive Phase 3 Backtesting Workspace."""
    st.title("Backtesting Workspace")

    datasets = data_mgr.list_datasets()
    if not datasets:
        st.warning("No datasets indexed yet. Open Historical Data Manager first.")
        return

    available_symbols = []
    for sym in registry.list_symbols():
        if any(d["symbol"] == sym for d in datasets):
            available_symbols.append(sym)

    c1, c2, c3, c4 = st.columns(4)
    symbol = c1.selectbox("Instrument", available_symbols, index=0)
    sym_tfs = [d["timeframe"] for d in datasets if d["symbol"] == symbol]
    default_tf_idx = sym_tfs.index("h1") if "h1" in sym_tfs else 0
    timeframe = c2.selectbox("Timeframe", sym_tfs, index=default_tf_idx, format_func=str.upper)
    ds_meta = next(d for d in datasets if d["symbol"] == symbol and d["timeframe"] == timeframe)

    start_default = max(ds_meta["start_utc"][:10], "2020-01-01")
    start_date = c3.text_input("Start Date (UTC)", value=start_default)
    end_date = c4.text_input("End Date (UTC)", value=ds_meta["end_utc"][:10])

    all_strategies = _get_demo_strategies(symbol=symbol, timeframe=timeframe)
    preset_name = st.selectbox("Strategy", list(all_strategies.keys()))
    base_strat = all_strategies[preset_name]
    st.caption(base_strat.description)

    with st.expander("Execution, Risk & Trade Management Settings", expanded=True):
        ec1, ec2, ec3, ec4 = st.columns(4)
        broker_profile = ec1.selectbox("Broker Profile", registry.list_broker_profiles(), index=0)
        inst_spec = registry.get(symbol, broker_profile=broker_profile)
        initial_balance = ec2.number_input("Initial Balance (USD)", min_value=100.0, value=10000.0, step=1000.0)
        spread_pips = ec3.number_input("Spread (pips)", min_value=0.0, value=float(inst_spec.default_spread_pips), step=0.1)
        comm_per_lot = ec4.number_input("Commission / Lot (USD)", min_value=0.0, value=float(inst_spec.default_commission_per_lot), step=0.5)

        rc1, rc2, rc3, rc4 = st.columns(4)
        risk_mode = rc1.selectbox("Risk Sizing Mode", ["percent", "fixed_usd", "fixed_lots"], index=0)
        risk_val = rc2.number_input("Risk Value (% / $ / lots)", min_value=0.01, value=1.0, step=0.25)
        sl_val = rc3.number_input("SL Value (ATR mult / pips)", min_value=0.1, value=float(base_strat.sl_value), step=0.5)
        tp_rr = rc4.number_input("TP R:R Multiple", min_value=0.5, value=float(base_strat.tp_value), step=0.5)

        tc1, tc2, tc3, tc4 = st.columns(4)
        slippage_pips = tc1.number_input("Slippage (pips)", min_value=0.0, value=0.0, step=0.1)
        delay_bars = tc2.number_input("Execution Delay (bars)", min_value=0, max_value=5, value=0, step=1)
        ambig_policy = tc3.selectbox("Ambiguous Bar Policy", ["conservative_sl_first", "optimistic_tp_first"], index=0)
        has_ltf = any(d["symbol"] == symbol and d["timeframe"] == "m1" for d in datasets)
        use_ltf = tc4.checkbox("Use M1 LTF Tie-Breaker", value=has_ltf, disabled=not has_ltf)

        tm1, tm2, tm3, tm4 = st.columns(4)
        be_r = tm1.number_input("Break-Even Trigger (R, 0=off)", min_value=0.0, value=0.0, step=0.25)
        trail_mode = tm2.selectbox("Trailing Stop", ["none", "pips", "atr"], index=0)
        trail_val = tm3.number_input("Trailing Distance", min_value=0.0, value=15.0, step=1.0)
        partial_pct = tm4.number_input("Partial Close @ 1R (0-0.9)", min_value=0.0, max_value=0.9, value=0.0, step=0.25)

    if st.button("Run Event-Driven Backtest", type="primary", width="stretch"):
        with st.spinner(f"Loading {symbol} {timeframe.upper()} and executing candle-by-candle backtest..."):
            df_ohlcv = data_mgr.load_candles(symbol, timeframe, start_utc=start_date, end_utc=end_date)
            if len(df_ohlcv) < 50:
                st.error("Insufficient candles in selected date range (need at least 50 bars).")
                return

            ltf_df = None
            if use_ltf and has_ltf and timeframe != "m1":
                ltf_df = data_mgr.load_candles(symbol, "m1", start_utc=start_date, end_utc=end_date)

            htf_data = {}
            for htf_tf in base_strat.higher_timeframes:
                if any(d["symbol"] == symbol and d["timeframe"] == htf_tf for d in datasets):
                    htf_data[htf_tf] = data_mgr.load_candles(symbol, htf_tf, start_utc=start_date, end_utc=end_date)

            strat = StrategySpec(
                strategy_id=base_strat.strategy_id,
                name=base_strat.name,
                version=base_strat.version,
                creation_method=base_strat.creation_method,
                description=base_strat.description,
                symbol=symbol,
                timeframe=timeframe,
                higher_timeframes=base_strat.higher_timeframes,
                strategy_type=base_strat.strategy_type,
                params=base_strat.params,
                long_entry=base_strat.long_entry,
                short_entry=base_strat.short_entry,
                long_exit=base_strat.long_exit,
                short_exit=base_strat.short_exit,
                order_type=base_strat.order_type,
                order_offset_pips=base_strat.order_offset_pips,
                order_expiry_bars=base_strat.order_expiry_bars,
                sl_mode=base_strat.sl_mode,
                sl_value=float(sl_val),
                tp_mode=base_strat.tp_mode,
                tp_value=float(tp_rr),
                trade_management=TradeManagementSpec(
                    breakeven_r=float(be_r) if be_r > 0 else None,
                    trailing_mode=trail_mode,
                    trailing_value=float(trail_val),
                    partial_close_r=1.0 if partial_pct > 0 else None,
                    partial_close_pct=float(partial_pct),
                ),
                risk=RiskConfig(
                    risk_mode=risk_mode,
                    risk_value=float(risk_val),
                    max_open_positions=base_strat.risk.max_open_positions,
                    max_trades_per_day=base_strat.risk.max_trades_per_day,
                    allowed_sessions=base_strat.risk.allowed_sessions,
                ),
                python_code=base_strat.python_code,
            )
            exec_cfg = ExecutionConfig(
                spread_pips=float(spread_pips),
                commission_per_lot=float(comm_per_lot),
                slippage_pips=float(slippage_pips),
                execution_delay_bars=int(delay_bars),
                ambiguous_bar_policy=ambig_policy,
                use_ltf_resolution=bool(use_ltf),
                ltf_timeframe="m1",
            )
            engine = BacktestEngine(registry=registry)
            result = engine.run(
                df=df_ohlcv,
                strategy=strat,
                initial_balance=float(initial_balance),
                broker_profile=broker_profile,
                execution_config=exec_cfg,
                ltf_df=ltf_df,
                htf_data=htf_data or None,
                dataset_id=ds_meta["dataset_id"],
                price_side=ds_meta["price_side"],
            )
            db.save_backtest_result(result)
            st.session_state["last_backtest_result"] = result
            st.success(
                f"Backtest `{result.backtest_id}` complete and saved to SQLite "
                f"({result.analytics.total_trades} trades over {len(df_ohlcv):,} bars)."
            )

    result: BacktestResult | None = st.session_state.get("last_backtest_result")
    if result is not None:
        a = result.analytics
        st.subheader(f"Results: {result.strategy.name} ({result.instrument_spec.symbol} {result.strategy.timeframe.upper()})")
        st.info(result.manifest["execution_assumptions"]["bid_only_disclosure"])

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Net Profit", f"${a.net_profit_usd:,.2f}", f"{a.net_return_pct:+.2f}%")
        m2.metric("Total Trades", f"{a.total_trades}", f"WR {a.win_rate_pct:.1f}%")
        m3.metric("Profit Factor", f"{a.profit_factor:.2f}" if a.profit_factor is not None else "N/A")
        m4.metric("Max Drawdown", f"{a.max_drawdown_pct:.2f}%", f"-${a.max_drawdown_usd:,.2f}")
        m5.metric("Expectancy", f"${a.expectancy_usd:,.2f}", f"{a.expectancy_r:.2f}R" if a.expectancy_r is not None else None)

        m6, m7, m8, m9, m10 = st.columns(5)
        m6.metric("Avg Win / Loss", f"${a.average_win_usd:,.2f} / ${a.average_loss_usd:,.2f}")
        m7.metric("Sharpe / Sortino", f"{a.sharpe_ratio or 0:.2f} / {a.sortino_ratio or 0:.2f}")
        m8.metric("Max Streaks (W/L)", f"{a.max_consecutive_wins} / {a.max_consecutive_losses}")
        m9.metric("Recovery Factor", f"{a.recovery_factor:.2f}" if a.recovery_factor is not None else "N/A")
        m10.metric("Total Trading Costs", f"${a.total_trading_costs_usd:,.2f}")

        _render_equity_charts(result)

        if result.trades:
            trades_df = pd.DataFrame([t.__dict__ for t in result.trades])
            st.plotly_chart(build_monthly_heatmap(trades_df), width="stretch")
            fig_pnl, fig_r, fig_dur = build_distribution_figures(trades_df)
            dc1, dc2, dc3 = st.columns(3)
            dc1.plotly_chart(fig_pnl, width="stretch")
            dc2.plotly_chart(fig_r, width="stretch")
            dc3.plotly_chart(fig_dur, width="stretch")

        tab_sess, tab_month, tab_dir, tab_manifest = st.tabs(
            ["Session Performance", "Monthly Performance", "Long vs Short", "Reproducibility Manifest"]
        )
        with tab_sess:
            st.dataframe(pd.DataFrame(a.session_performance), width="stretch", hide_index=True)
        with tab_month:
            st.dataframe(pd.DataFrame(a.monthly_performance), width="stretch", hide_index=True)
        with tab_dir:
            st.dataframe(pd.DataFrame(a.long_vs_short), width="stretch", hide_index=True)
        with tab_manifest:
            st.json(result.manifest)
