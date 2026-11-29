from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import pandas as pd

from src.core.calculator_engine import (
    calculate_commission,
    calculate_pnl,
    calculate_spread_cost,
)
from src.core.instrument_specs import InstrumentSpec


@dataclass(frozen=True)
class ExecutionConfig:
    """Explicit, documented execution and cost assumptions."""

    spread_pips: float | None = None  # None -> use InstrumentSpec.default_spread_pips
    commission_per_lot: float | None = None  # None -> use InstrumentSpec.default_commission_per_lot
    slippage_pips: float = 0.0
    execution_delay_bars: int = 0
    ambiguous_bar_policy: str = "conservative_sl_first"  # or 'optimistic_tp_first'
    use_ltf_resolution: bool = True
    ltf_timeframe: str = "m1"


@dataclass
class PendingOrder:
    """Order queued after signal bar close for activation on future bars."""

    order_id: str
    direction: str  # 'long' | 'short'
    order_type: str  # 'market' | 'limit' | 'stop'
    limit_or_stop_price: float | None
    stop_loss: float
    take_profit: float | None
    activate_bar: int
    expires_bar: int
    entry_reason: str


@dataclass
class OpenPosition:
    """Active open position tracked candle-by-candle."""

    position_id: str
    symbol: str
    timeframe: str
    direction: str
    entry_time: pd.Timestamp
    entry_price: float
    initial_lots: float
    remaining_lots: float
    initial_stop_loss: float
    stop_loss: float
    take_profit: float | None
    initial_risk_usd: float
    entry_commission_usd: float
    entry_spread_cost_usd: float
    entry_slippage_cost_usd: float
    entry_reason: str
    entry_bar_index: int
    partial_booked: bool = False
    partial_realized_pnl_usd: float = 0.0
    partial_exit_notes: list[str] = field(default_factory=list)
    breakeven_triggered: bool = False


@dataclass(frozen=True)
class ClosedTrade:
    """Complete auditable trade record meeting all specification requirements."""

    trade_id: str
    symbol: str
    timeframe: str
    direction: str
    entry_time_utc: str
    entry_price: float
    exit_time_utc: str
    exit_price: float
    position_size_lots: float
    stop_loss: float
    take_profit: float | None
    initial_risk_usd: float
    gross_pnl_usd: float
    net_pnl_usd: float
    r_multiple: float | None
    trading_costs_usd: float
    spread_cost_usd: float
    commission_usd: float
    slippage_cost_usd: float
    entry_reason: str
    exit_reason: str
    resolution_method: str
    duration_bars: int
    session_name: str


def _bar_bid_ask(
    bar: pd.Series,
    spread_price: float,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Return (bid_o, bid_h, bid_l, bid_c, ask_o, ask_h, ask_l, ask_c)."""
    bo = float(bar["open"])
    bh = float(bar["high"])
    bl = float(bar["low"])
    bc = float(bar["close"])
    if "ask_open" in bar and pd.notna(bar["ask_open"]):
        ao = float(bar["ask_open"])
        ah = float(bar["ask_high"])
        al = float(bar["ask_low"])
        ac = float(bar["ask_close"])
    else:
        ao = bo + spread_price
        ah = bh + spread_price
        al = bl + spread_price
        ac = bc + spread_price
    return bo, bh, bl, bc, ao, ah, al, ac


def try_fill_pending_order(
    order: PendingOrder,
    bar: pd.Series,
    bar_index: int,
    spec: InstrumentSpec,
    exec_cfg: ExecutionConfig,
) -> tuple[bool, float | None, float]:
    """Check whether a pending order fills on `bar`. Returns (filled, fill_price, slippage_px)."""
    if bar_index < order.activate_bar or bar_index > order.expires_bar:
        return False, None, 0.0

    spread_pips = spec.default_spread_pips if exec_cfg.spread_pips is None else exec_cfg.spread_pips
    spread_px = spec.pips_to_price_diff(spread_pips)
    slip_px = spec.pips_to_price_diff(exec_cfg.slippage_pips)
    bo, bh, bl, _, ao, ah, al, _ = _bar_bid_ask(bar, spread_px)
    is_long = order.direction == "long"

    otype = order.order_type.lower()
    if otype == "market":
        raw_px = (ao + slip_px) if is_long else (bo - slip_px)
        return True, spec.round_price(raw_px), slip_px

    target = float(order.limit_or_stop_price or 0.0)
    if otype == "limit":
        if is_long and al <= target:
            fill = min(ao, target)
            return True, spec.round_price(fill), 0.0
        if not is_long and bh >= target:
            fill = max(bo, target)
            return True, spec.round_price(fill), 0.0
        return False, None, 0.0

    if otype == "stop":
        if is_long and ah >= target:
            fill = max(ao, target) + slip_px
            return True, spec.round_price(fill), slip_px
        if not is_long and bl <= target:
            fill = min(bo, target) - slip_px
            return True, spec.round_price(fill), slip_px
        return False, None, 0.0

    raise ValueError(f"Unsupported order_type '{order.order_type}'.")


def resolve_bar_exit(
    pos: OpenPosition,
    bar: pd.Series,
    spec: InstrumentSpec,
    exec_cfg: ExecutionConfig,
    ltf_slice: pd.DataFrame | None = None,
    force_signal_exit: bool = False,
) -> tuple[str | None, float | None, str]:
    """Check SL/TP/signal exit on `bar` with optional LTF disambiguation.

    Returns (exit_reason, exit_price, resolution_method) or (None, None, '').
    """
    spread_pips = spec.default_spread_pips if exec_cfg.spread_pips is None else exec_cfg.spread_pips
    spread_px = spec.pips_to_price_diff(spread_pips)
    slip_px = spec.pips_to_price_diff(exec_cfg.slippage_pips)
    bo, bh, bl, bc, ao, ah, al, ac = _bar_bid_ask(bar, spread_px)
    is_long = pos.direction == "long"

    def _check_single_bar(
        c_bo: float, c_bh: float, c_bl: float, c_ao: float, c_ah: float, c_al: float
    ) -> tuple[bool, bool, float, float]:
        if is_long:
            sl_hit = c_bl <= pos.stop_loss
            tp_hit = pos.take_profit is not None and c_bh >= pos.take_profit
            sl_px = min(c_bo, pos.stop_loss) - slip_px
            tp_px = float(pos.take_profit) if pos.take_profit is not None else 0.0
        else:
            sl_hit = c_ah >= pos.stop_loss
            tp_hit = pos.take_profit is not None and c_al <= pos.take_profit
            sl_px = max(c_bo + spread_px, pos.stop_loss) + slip_px
            tp_px = float(pos.take_profit) if pos.take_profit is not None else 0.0
        return sl_hit, tp_hit, spec.round_price(sl_px), spec.round_price(tp_px)

    sl_hit, tp_hit, sl_px, tp_px = _check_single_bar(bo, bh, bl, ao, ah, al)

    if sl_hit and not tp_hit:
        reason = "Break-Even Stop" if pos.breakeven_triggered and abs(pos.stop_loss - pos.entry_price) <= spread_px else "Stop Loss"
        return reason, sl_px, "single_bar"

    if tp_hit and not sl_hit:
        return "Take Profit", tp_px, "single_bar"

    if sl_hit and tp_hit:
        if exec_cfg.use_ltf_resolution and ltf_slice is not None and not ltf_slice.empty:
            for _, sub in ltf_slice.iterrows():
                s_bo, s_bh, s_bl, _, s_ao, s_ah, s_al, _ = _bar_bid_ask(sub, spread_px)
                s_sl, s_tp, s_sl_px, s_tp_px = _check_single_bar(s_bo, s_bh, s_bl, s_ao, s_ah, s_al)
                if s_sl and not s_tp:
                    return "Stop Loss", s_sl_px, f"ltf_{exec_cfg.ltf_timeframe}"
                if s_tp and not s_sl:
                    return "Take Profit", s_tp_px, f"ltf_{exec_cfg.ltf_timeframe}"
                if s_sl and s_tp:
                    # Same sub-bar ambiguity -> documented fallback
                    if exec_cfg.ambiguous_bar_policy == "optimistic_tp_first":
                        return "Take Profit", s_tp_px, f"ltf_{exec_cfg.ltf_timeframe}_fallback_tp"
                    return "Stop Loss", s_sl_px, f"ltf_{exec_cfg.ltf_timeframe}_conservative_sl"

        if exec_cfg.ambiguous_bar_policy == "optimistic_tp_first":
            return "Take Profit", tp_px, "ambiguous_optimistic_tp_first"
        return "Stop Loss", sl_px, "ambiguous_conservative_sl_first"

    if force_signal_exit:
        sig_px = (bc - slip_px) if is_long else (ac + slip_px)
        return "Exit Signal", spec.round_price(sig_px), "signal_close"

    return None, None, ""


def close_position_record(
    pos: OpenPosition,
    exit_time: pd.Timestamp,
    exit_price: float,
    exit_bar_index: int,
    exit_reason: str,
    resolution_method: str,
    session_name: str,
    spec: InstrumentSpec,
    exec_cfg: ExecutionConfig,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> ClosedTrade:
    """Compute final P&L, costs, and R-multiple and emit immutable ClosedTrade."""
    comm_per_lot = (
        spec.default_commission_per_lot
        if exec_cfg.commission_per_lot is None
        else exec_cfg.commission_per_lot
    )
    spread_pips = spec.default_spread_pips if exec_cfg.spread_pips is None else exec_cfg.spread_pips

    rem_pnl = calculate_pnl(
        spec=spec,
        direction=pos.direction,
        entry_price=pos.entry_price,
        exit_price=exit_price,
        lots=pos.remaining_lots,
        commission=0.0,
        account_currency=account_currency,
        fx_rates=fx_rates,
    )
    total_gross = rem_pnl.gross_pnl + pos.partial_realized_pnl_usd
    total_comm = calculate_commission(comm_per_lot, pos.initial_lots)
    spread_cost = calculate_spread_cost(
        spec, spread_pips, pos.initial_lots, price=pos.entry_price, account_currency=account_currency, fx_rates=fx_rates
    )
    slip_cost = (
        spec.value_per_price_move(
            spec.pips_to_price_diff(exec_cfg.slippage_pips),
            lots=pos.initial_lots,
            price=pos.entry_price,
            account_currency=account_currency,
            fx_rates=fx_rates,
        )
        if exec_cfg.slippage_pips > 0
        else 0.0
    )
    # Note: spread is already embedded in Ask/Bid fill prices; total_costs tracks commission + spread + slippage for transparency,
    # while net_pnl deducts commission (since gross_pnl already used Ask/Bid fill prices including spread & slippage).
    total_costs = total_comm + spread_cost + slip_cost
    net_pnl = total_gross - total_comm
    r_mult = (net_pnl / pos.initial_risk_usd) if pos.initial_risk_usd > 0 else None

    return ClosedTrade(
        trade_id=pos.position_id,
        symbol=pos.symbol,
        timeframe=pos.timeframe,
        direction=pos.direction,
        entry_time_utc=pd.Timestamp(pos.entry_time).isoformat(),
        entry_price=pos.entry_price,
        exit_time_utc=pd.Timestamp(exit_time).isoformat(),
        exit_price=exit_price,
        position_size_lots=pos.initial_lots,
        stop_loss=pos.initial_stop_loss,
        take_profit=pos.take_profit,
        initial_risk_usd=round(pos.initial_risk_usd, 4),
        gross_pnl_usd=round(total_gross, 4),
        net_pnl_usd=round(net_pnl, 4),
        r_multiple=round(r_mult, 4) if r_mult is not None else None,
        trading_costs_usd=round(total_costs, 4),
        spread_cost_usd=round(spread_cost, 4),
        commission_usd=round(total_comm, 4),
        slippage_cost_usd=round(slip_cost, 4),
        entry_reason=pos.entry_reason,
        exit_reason=exit_reason if not pos.partial_exit_notes else f"{exit_reason} (+partial)",
        resolution_method=resolution_method,
        duration_bars=max(1, exit_bar_index - pos.entry_bar_index),
        session_name=session_name,
    )
