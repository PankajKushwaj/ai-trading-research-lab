from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from config.settings import APP_VERSION, DEFAULT_EXECUTION_ASSUMPTIONS, TIMEFRAME_MINUTES
from src.analytics.analytics import AnalyticsReport, compute_performance_analytics
from src.core.calculator_engine import calculate_commission, calculate_pnl, calculate_spread_cost
from src.core.instrument_specs import InstrumentRegistry, InstrumentSpec
from src.core.risk_manager import RiskManager
from src.engine.execution_engine import (
    ClosedTrade,
    ExecutionConfig,
    OpenPosition,
    PendingOrder,
    _bar_bid_ask,
    close_position_record,
    resolve_bar_exit,
    try_fill_pending_order,
)
from src.strategy.schema import StrategySpec
from src.strategy.strategy_engine import StrategySignal, generate_strategy_signals


@dataclass
class BacktestResult:
    """Reproducible output of a single historical backtest run."""

    backtest_id: str
    strategy: StrategySpec
    instrument_spec: InstrumentSpec
    execution_config: ExecutionConfig
    initial_balance: float
    dataset_id: str
    dataset_start_utc: str
    dataset_end_utc: str
    price_side: str
    trades: list[ClosedTrade]
    equity_curve: pd.DataFrame
    analytics: AnalyticsReport
    manifest: dict[str, Any]


def _update_trade_management(
    pos: OpenPosition,
    bar: pd.Series,
    strat: StrategySpec,
    spec: InstrumentSpec,
    exec_cfg: ExecutionConfig,
    account_currency: str,
    fx_rates: Mapping[str, float] | None,
) -> float:
    """Apply causal partial close, break-even, and trailing stop AFTER bar exit checks.

    Returns realized partial P&L in account_currency (0.0 if none).
    """
    tm = strat.trade_management
    is_long = pos.direction == "long"
    risk_dist = abs(pos.entry_price - pos.initial_stop_loss)
    if risk_dist <= 0:
        return 0.0

    spread_pips = spec.default_spread_pips if exec_cfg.spread_pips is None else exec_cfg.spread_pips
    spread_px = spec.pips_to_price_diff(spread_pips)
    bo, bh, bl, bc, ao, ah, al, ac = _bar_bid_ask(bar, spread_px)
    fav_px = bh if is_long else al
    realized_partial = 0.0

    # 1. Partial profit booking
    if (
        not pos.partial_booked
        and tm.partial_close_r is not None
        and tm.partial_close_r > 0
        and 0.0 < tm.partial_close_pct < 1.0
    ):
        target_px = (
            pos.entry_price + tm.partial_close_r * risk_dist
            if is_long
            else pos.entry_price - tm.partial_close_r * risk_dist
        )
        hit = (fav_px >= target_px) if is_long else (fav_px <= target_px)
        if hit:
            close_lots = spec.normalize_lots(pos.initial_lots * tm.partial_close_pct)
            rem_lots = round(pos.remaining_lots - close_lots, 8)
            if close_lots >= spec.min_lot and rem_lots >= spec.min_lot:
                pnl = calculate_pnl(
                    spec=spec,
                    direction=pos.direction,
                    entry_price=pos.entry_price,
                    exit_price=spec.round_price(target_px),
                    lots=close_lots,
                    commission=0.0,
                    account_currency=account_currency,
                    fx_rates=fx_rates,
                )
                pos.partial_booked = True
                pos.remaining_lots = rem_lots
                pos.partial_realized_pnl_usd += pnl.gross_pnl
                pos.partial_exit_notes.append(f"Partial {close_lots} lots @ {tm.partial_close_r}R")
                realized_partial = pnl.gross_pnl

    # 2. Break-even move (takes effect for next bar)
    if not pos.breakeven_triggered and tm.breakeven_r is not None and tm.breakeven_r > 0:
        be_trigger_px = (
            pos.entry_price + tm.breakeven_r * risk_dist
            if is_long
            else pos.entry_price - tm.breakeven_r * risk_dist
        )
        if (is_long and fav_px >= be_trigger_px) or (not is_long and fav_px <= be_trigger_px):
            offset = spec.pips_to_price_diff(tm.breakeven_offset_pips)
            new_sl = spec.round_price(pos.entry_price + offset if is_long else pos.entry_price - offset)
            if (is_long and new_sl > pos.stop_loss) or (not is_long and new_sl < pos.stop_loss):
                pos.stop_loss = new_sl
                pos.breakeven_triggered = True

    # 3. Trailing stop (strictly ratchets forward on closed bar)
    t_mode = tm.trailing_mode.strip().lower()
    if t_mode in ("pips", "atr") and tm.trailing_value > 0:
        if t_mode == "pips":
            trail_dist = spec.pips_to_price_diff(tm.trailing_value)
        else:
            atr_val = float(bar.get("atr", np.nan))
            trail_dist = (atr_val * tm.trailing_value) if not np.isnan(atr_val) else 0.0
        if trail_dist > 0:
            candidate = spec.round_price((bc - trail_dist) if is_long else (ac + trail_dist))
            if (is_long and candidate > pos.stop_loss and candidate < bc) or (
                not is_long and candidate < pos.stop_loss and candidate > ac
            ):
                pos.stop_loss = candidate

    return realized_partial


class BacktestEngine:
    """Event-driven candle-by-candle backtesting engine with zero look-ahead bias."""

    def __init__(self, registry: InstrumentRegistry | None = None) -> None:
        self.registry = registry or InstrumentRegistry()

    def run(
        self,
        df: pd.DataFrame,
        strategy: StrategySpec,
        initial_balance: float = 10_000.0,
        broker_profile: str | None = None,
        execution_config: ExecutionConfig | None = None,
        ltf_df: pd.DataFrame | None = None,
        htf_data: Mapping[str, pd.DataFrame] | None = None,
        dataset_id: str | None = None,
        price_side: str = "BID",
        account_currency: str = "USD",
        fx_rates: Mapping[str, float] | None = None,
        prepared: bool = False,
    ) -> BacktestResult:
        if df.empty:
            raise ValueError("Cannot run backtest on an empty dataset.")

        exec_cfg = execution_config or ExecutionConfig()
        inst_spec = self.registry.get(strategy.symbol, broker_profile=broker_profile)
        enriched, signals, long_exit_mask, short_exit_mask = generate_strategy_signals(
            df=df,
            strat=strategy,
            inst_spec=inst_spec,
            htf_data=htf_data,
            prepared=prepared,
        )

        # Index signals by emitting bar index (emitted on bar i close, executed >= i + 1)
        sig_by_bar: dict[int, list[StrategySignal]] = {}
        for sig in signals:
            sig_by_bar.setdefault(sig.bar_index, []).append(sig)

        # Prepare LTF lookup timestamps for fast slicing on ambiguous candles
        ltf_indexed: pd.DataFrame | None = None
        ltf_ts_ns: np.ndarray | None = None
        tf_minutes = TIMEFRAME_MINUTES[strategy.timeframe.lower()]
        if exec_cfg.use_ltf_resolution and ltf_df is not None and not ltf_df.empty:
            ltf_indexed = ltf_df.sort_values("timestamp").reset_index(drop=True)
            ltf_ts_ns = (
                pd.to_datetime(ltf_indexed["timestamp"], utc=True)
                .dt.as_unit("ns")
                .astype("int64")
                .to_numpy()
            )

        risk_mgr = RiskManager(strategy.risk, initial_balance=initial_balance)
        open_positions: list[OpenPosition] = []
        pending_orders: list[PendingOrder] = []
        closed_trades: list[ClosedTrade] = []
        equity_rows: list[dict[str, Any]] = []

        spread_pips = inst_spec.default_spread_pips if exec_cfg.spread_pips is None else exec_cfg.spread_pips
        comm_per_lot = inst_spec.default_commission_per_lot if exec_cfg.commission_per_lot is None else exec_cfg.commission_per_lot
        spread_px = inst_spec.pips_to_price_diff(spread_pips)

        balance = float(initial_balance)
        trade_seq = 0
        n_bars = len(enriched)
        cancel_pending_mask = enriched.attrs.get("_py_cancel_pending")

        for i in range(n_bars):
            bar = enriched.iloc[i]
            ts = pd.Timestamp(bar["timestamp"])
            session_name = str(bar.get("primary_session", "Unknown"))

            # Mark-to-market unrealized PnL at bar open for daily risk check
            open_mtm = 0.0
            for pos in open_positions:
                mtm_px = float(bar["open"]) if pos.direction == "long" else float(bar["open"]) + spread_px
                open_mtm += calculate_pnl(
                    inst_spec, pos.direction, pos.entry_price, mtm_px, pos.remaining_lots,
                    account_currency=account_currency, fx_rates=fx_rates,
                ).gross_pnl
            risk_mgr.on_new_bar(ts, balance + open_mtm)

            # 1. Try filling pending orders activated on this bar
            if cancel_pending_mask is not None and i > 0 and bool(cancel_pending_mask.iloc[i - 1]):
                pending_orders = []
            still_pending: list[PendingOrder] = []
            for order in pending_orders:
                if i > order.expires_bar:
                    continue
                filled, fill_px, slip_px = try_fill_pending_order(order, bar, i, inst_spec, exec_cfg)
                if not filled or fill_px is None:
                    still_pending.append(order)
                    continue

                # Validate risk at fill time
                open_risk = sum(p.initial_risk_usd for p in open_positions)
                sizing = risk_mgr.size_position(
                    spec=inst_spec,
                    account_equity=balance,
                    entry_price=fill_px,
                    stop_loss=order.stop_loss,
                    account_currency=account_currency,
                    fx_rates=fx_rates,
                )
                if sizing.lots <= 0:
                    continue

                allowed, _ = risk_mgr.can_open_trade(
                    open_positions_count=len(open_positions),
                    open_risk_usd=open_risk,
                    proposed_risk_usd=sizing.actual_risk_amount,
                    current_equity=balance,
                    session_name=session_name,
                )
                if not allowed:
                    continue

                trade_seq += 1
                comm_usd = calculate_commission(comm_per_lot, sizing.lots)
                spread_usd = calculate_spread_cost(
                    inst_spec, spread_pips, sizing.lots, price=fill_px, account_currency=account_currency, fx_rates=fx_rates
                )
                slip_usd = (
                    inst_spec.value_per_price_move(slip_px, lots=sizing.lots, price=fill_px, account_currency=account_currency, fx_rates=fx_rates)
                    if slip_px > 0 else 0.0
                )
                pos = OpenPosition(
                    position_id=f"T-{trade_seq:05d}",
                    symbol=inst_spec.symbol,
                    timeframe=strategy.timeframe.lower(),
                    direction=order.direction,
                    entry_time=ts,
                    entry_price=fill_px,
                    initial_lots=sizing.lots,
                    remaining_lots=sizing.lots,
                    initial_stop_loss=order.stop_loss,
                    stop_loss=order.stop_loss,
                    take_profit=order.take_profit,
                    initial_risk_usd=sizing.actual_risk_amount,
                    entry_commission_usd=comm_usd,
                    entry_spread_cost_usd=spread_usd,
                    entry_slippage_cost_usd=slip_usd,
                    entry_reason=order.entry_reason,
                    entry_bar_index=i,
                )
                open_positions.append(pos)
                risk_mgr.record_trade_opened()
            pending_orders = still_pending

            # 2. Check exits on open positions
            still_open: list[OpenPosition] = []
            for pos in open_positions:
                sig_exit = (
                    bool(long_exit_mask.iloc[i]) if pos.direction == "long" else bool(short_exit_mask.iloc[i])
                ) and (i > pos.entry_bar_index)

                # Slice LTF only if both SL and TP could be hit on this bar
                ltf_slice = None
                if ltf_indexed is not None and ltf_ts_ns is not None and pos.take_profit is not None:
                    _, bh, bl, _, _, ah, al, _ = _bar_bid_ask(bar, spread_px)
                    both_hit = (
                        (bl <= pos.stop_loss and bh >= pos.take_profit)
                        if pos.direction == "long"
                        else (ah >= pos.stop_loss and al <= pos.take_profit)
                    )
                    if both_hit:
                        start_ns = ts.as_unit("ns").value
                        end_ns = (ts + pd.Timedelta(minutes=tf_minutes)).as_unit("ns").value
                        lo_idx = int(np.searchsorted(ltf_ts_ns, start_ns, side="left"))
                        hi_idx = int(np.searchsorted(ltf_ts_ns, end_ns, side="left"))
                        if hi_idx > lo_idx:
                            ltf_slice = ltf_indexed.iloc[lo_idx:hi_idx]

                exit_reason, exit_px, res_method = resolve_bar_exit(
                    pos=pos,
                    bar=bar,
                    spec=inst_spec,
                    exec_cfg=exec_cfg,
                    ltf_slice=ltf_slice,
                    force_signal_exit=sig_exit,
                )
                if exit_reason is not None and exit_px is not None:
                    closed = close_position_record(
                        pos=pos,
                        exit_time=ts,
                        exit_price=exit_px,
                        exit_bar_index=i,
                        exit_reason=exit_reason,
                        resolution_method=res_method,
                        session_name=session_name,
                        spec=inst_spec,
                        exec_cfg=exec_cfg,
                        account_currency=account_currency,
                        fx_rates=fx_rates,
                    )
                    closed_trades.append(closed)
                    # Partial profit already credited on earlier bars; credit remaining + net comm delta
                    balance += closed.net_pnl_usd - pos.partial_realized_pnl_usd
                    risk_mgr.record_realized_pnl(closed.net_pnl_usd)
                else:
                    partial_pnl = _update_trade_management(
                        pos=pos,
                        bar=bar,
                        strat=strategy,
                        spec=inst_spec,
                        exec_cfg=exec_cfg,
                        account_currency=account_currency,
                        fx_rates=fx_rates,
                    )
                    if partial_pnl != 0.0:
                        balance += partial_pnl
                    still_open.append(pos)
            open_positions = still_open

            # 3. Record end-of-bar equity & drawdown
            close_mtm = 0.0
            for pos in open_positions:
                mtm_px = float(bar["close"]) if pos.direction == "long" else float(bar["close"]) + spread_px
                close_mtm += calculate_pnl(
                    inst_spec, pos.direction, pos.entry_price, mtm_px, pos.remaining_lots,
                    account_currency=account_currency, fx_rates=fx_rates,
                ).gross_pnl
            equity = balance + close_mtm
            equity_rows.append(
                {
                    "timestamp": ts,
                    "balance": round(balance, 4),
                    "equity": round(equity, 4),
                    "open_positions": len(open_positions),
                }
            )

            # 4. Queue signals emitted at bar `i` close for bar `i + 1 + delay`
            if i in sig_by_bar and i + 1 + exec_cfg.execution_delay_bars < n_bars:
                for sig in sig_by_bar[i]:
                    if strategy.risk.max_open_positions == 1 and (open_positions or pending_orders):
                        continue
                    act_bar = i + 1 + exec_cfg.execution_delay_bars
                    eff_order_type = (sig.order_type or strategy.order_type).lower()
                    if eff_order_type == "market":
                        exp_bar = act_bar
                    elif sig.order_expiry_bars is not None:
                        exp_bar = act_bar + max(0, sig.order_expiry_bars - 1)
                    else:
                        exp_bar = act_bar + strategy.order_expiry_bars
                    pending_orders.append(
                        PendingOrder(
                            order_id=f"ORD-{i}-{sig.direction}",
                            direction=sig.direction,
                            order_type=eff_order_type,
                            limit_or_stop_price=sig.order_price,
                            stop_loss=sig.stop_loss,
                            take_profit=sig.take_profit,
                            activate_bar=act_bar,
                            expires_bar=exp_bar,
                            entry_reason=sig.reason,
                        )
                    )

        eq_df = pd.DataFrame(equity_rows)
        if not eq_df.empty:
            eq_df["peak_equity"] = eq_df["equity"].cummax()
            eq_df["drawdown_usd"] = eq_df["peak_equity"] - eq_df["equity"]
            eq_df["drawdown_pct"] = (eq_df["drawdown_usd"] / eq_df["peak_equity"].replace(0.0, np.nan)) * 100.0
        analytics = compute_performance_analytics(
            trades=closed_trades,
            equity_curve=eq_df,
            initial_balance=initial_balance,
        )

        bt_id = f"BT-{uuid.uuid4().hex[:12]}"
        ds_id = dataset_id or f"{inst_spec.symbol}_{strategy.timeframe.lower()}"
        start_iso = pd.Timestamp(enriched["timestamp"].iloc[0]).isoformat()
        end_iso = pd.Timestamp(enriched["timestamp"].iloc[-1]).isoformat()
        manifest = {
            "backtest_id": bt_id,
            "dataset_id": ds_id,
            "dataset_start_utc": start_iso,
            "dataset_end_utc": end_iso,
            "bars_tested": n_bars,
            "strategy_id": strategy.strategy_id,
            "strategy_version": strategy.version,
            "instrument_spec": inst_spec.to_dict(),
            "execution_assumptions": {
                "price_side": price_side,
                "bid_only_disclosure": DEFAULT_EXECUTION_ASSUMPTIONS["bid_only_disclosure"]
                if price_side != "BID_ASK"
                else "Historical BID/ASK prices used directly.",
                "spread_pips": spread_pips,
                "commission_per_lot": comm_per_lot,
                "slippage_pips": exec_cfg.slippage_pips,
                "execution_delay_bars": exec_cfg.execution_delay_bars,
                "ambiguous_bar_policy": exec_cfg.ambiguous_bar_policy,
                "ltf_resolution_enabled": exec_cfg.use_ltf_resolution and ltf_indexed is not None,
                "ltf_timeframe": exec_cfg.ltf_timeframe if ltf_indexed is not None else None,
            },
            "backtest_config": {
                "initial_balance": initial_balance,
                "account_currency": account_currency,
                "broker_profile": inst_spec.broker_profile,
                "strategy": strategy.to_dict(),
            },
            "software_version": APP_VERSION,
        }

        return BacktestResult(
            backtest_id=bt_id,
            strategy=strategy,
            instrument_spec=inst_spec,
            execution_config=exec_cfg,
            initial_balance=initial_balance,
            dataset_id=ds_id,
            dataset_start_utc=start_iso,
            dataset_end_utc=end_iso,
            price_side=price_side,
            trades=closed_trades,
            equity_curve=eq_df,
            analytics=analytics,
            manifest=manifest,
        )
