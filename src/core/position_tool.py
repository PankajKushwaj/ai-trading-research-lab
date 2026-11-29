from __future__ import annotations

import uuid
from bisect import bisect_right
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

import pandas as pd

from config.settings import APP_VERSION
from src.analytics.analytics import compute_performance_analytics
from src.core.calculator_engine import (
    calculate_commission,
    calculate_pnl,
    calculate_position_size,
    calculate_spread_cost,
)
from src.core.instrument_specs import InstrumentSpec
from src.data.timeframe_manager import tag_trading_sessions
from src.engine.backtest_engine import BacktestResult, ClosedTrade, ExecutionConfig
from src.strategy.schema import StrategySpec


@dataclass
class PositionDrawing:
    """Market-coordinate anchored Long/Short position drawing."""

    drawing_id: str
    symbol: str
    direction: str  # "long" | "short"
    entry_ts: int   # UTC Unix seconds
    end_ts: int     # UTC Unix seconds
    entry_price: float
    stop_loss: float
    take_profit: float
    account_balance: float = 10000.0
    risk_pct: float = 1.0
    account_currency: str = "USD"
    quantity_override_lots: float | None = None
    locked: bool = False
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PositionDrawing":
        return cls(
            drawing_id=str(data.get("drawing_id") or f"pos_{uuid.uuid4().hex[:8]}"),
            symbol=str(data.get("symbol", "XAUUSD")).upper(),
            direction=str(data.get("direction", "long")).lower(),
            entry_ts=int(data["entry_ts"]),
            end_ts=int(data.get("end_ts", data["entry_ts"])),
            entry_price=float(data["entry_price"]),
            stop_loss=float(data["stop_loss"]),
            take_profit=float(data["take_profit"]),
            account_balance=float(data.get("account_balance", 10000.0)),
            risk_pct=float(data.get("risk_pct", 1.0)),
            account_currency=str(data.get("account_currency", "USD")).upper(),
            quantity_override_lots=(
                float(data["quantity_override_lots"])
                if data.get("quantity_override_lots") is not None and float(data["quantity_override_lots"]) > 0
                else None
            ),
            locked=bool(data.get("locked", False)),
            label=str(data.get("label", "")),
        )


def compute_position_metrics(
    drawing: PositionDrawing,
    spec: InstrumentSpec,
    current_price: float | None = None,
    fx_rates: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Calculate exact instrument-specific risk, reward, points, %, lots, and live P&L."""
    direction = drawing.direction.lower().strip()
    if direction not in ("long", "short"):
        return {"is_valid": False, "validation_error": f"Invalid direction '{drawing.direction}'."}

    entry = float(drawing.entry_price)
    sl = float(drawing.stop_loss)
    tp = float(drawing.take_profit)
    if entry <= 0 or sl <= 0 or tp <= 0:
        return {"is_valid": False, "validation_error": "Entry, Stop Loss, and Take Profit must be positive."}

    if direction == "long":
        risk_price = entry - sl
        reward_price = tp - entry
    else:
        risk_price = sl - entry
        reward_price = entry - tp

    if risk_price <= 0:
        return {
            "is_valid": False,
            "validation_error": (
                "LONG requires Stop Loss < Entry Price."
                if direction == "long"
                else "SHORT requires Stop Loss > Entry Price."
            ),
        }
    if reward_price <= 0:
        return {
            "is_valid": False,
            "validation_error": (
                "LONG requires Take Profit > Entry Price."
                if direction == "long"
                else "SHORT requires Take Profit < Entry Price."
            ),
        }

    sl_points = round(risk_price / spec.point_size, 1)
    tp_points = round(reward_price / spec.point_size, 1)
    sl_pips = round(risk_price / spec.pip_size, 2)
    tp_pips = round(reward_price / spec.pip_size, 2)
    sl_pct = round((risk_price / entry) * 100.0, 3)
    tp_pct = round((reward_price / entry) * 100.0, 3)
    rr_ratio = round(reward_price / risk_price, 2)

    if drawing.quantity_override_lots is not None and drawing.quantity_override_lots > 0:
        lots = spec.normalize_lots(drawing.quantity_override_lots)
    else:
        sizing = calculate_position_size(
            spec=spec,
            account_equity=drawing.account_balance,
            entry_price=entry,
            stop_loss=sl,
            risk_mode="percent",
            risk_value=drawing.risk_pct,
            account_currency=drawing.account_currency,
            fx_rates=fx_rates,
        )
        lots = sizing.lots

    units = round(lots * spec.contract_size, 2)
    sl_pnl = calculate_pnl(
        spec=spec,
        direction=direction,
        entry_price=entry,
        exit_price=sl,
        lots=lots,
        account_currency=drawing.account_currency,
        fx_rates=fx_rates,
    )
    tp_pnl = calculate_pnl(
        spec=spec,
        direction=direction,
        entry_price=entry,
        exit_price=tp,
        lots=lots,
        account_currency=drawing.account_currency,
        fx_rates=fx_rates,
    )
    risk_amount = round(abs(sl_pnl.net_pnl), 2)
    reward_amount = round(tp_pnl.net_pnl, 2)

    open_pnl = 0.0
    if current_price is not None and current_price > 0:
        live = calculate_pnl(
            spec=spec,
            direction=direction,
            entry_price=entry,
            exit_price=float(current_price),
            lots=lots,
            account_currency=drawing.account_currency,
            fx_rates=fx_rates,
        )
        open_pnl = round(live.net_pnl, 2)

    return {
        "is_valid": True,
        "validation_error": "",
        "direction": direction,
        "symbol": spec.symbol,
        "contract_size": spec.contract_size,
        "price_decimals": spec.price_decimals,
        "point_size": spec.point_size,
        "pip_size": spec.pip_size,
        "entry_price": round(entry, spec.price_decimals),
        "stop_loss": round(sl, spec.price_decimals),
        "take_profit": round(tp, spec.price_decimals),
        "sl_points": sl_points,
        "tp_points": tp_points,
        "sl_pips": sl_pips,
        "tp_pips": tp_pips,
        "sl_pct": sl_pct,
        "tp_pct": tp_pct,
        "rr_ratio": rr_ratio,
        "lots": lots,
        "units": units,
        "risk_amount": risk_amount,
        "reward_amount": reward_amount,
        "open_pnl": open_pnl,
        "account_currency": drawing.account_currency,
    }


def convert_drawing_to_backtest_result(
    drawing: PositionDrawing,
    df_candles: pd.DataFrame,
    spec: InstrumentSpec,
    timeframe: str = "h1",
    spread_pips: float | None = None,
    commission_per_lot: float | None = None,
    slippage_pips: float = 0.0,
) -> BacktestResult:
    """Convert an interactive Long/Short drawing into a verified BacktestResult on real candles."""
    if df_candles.empty:
        raise ValueError("Cannot simulate drawing on an empty candle dataframe.")

    metrics = compute_position_metrics(drawing, spec)
    if not metrics["is_valid"]:
        raise ValueError(metrics["validation_error"])

    df = df_candles.sort_values("timestamp").reset_index(drop=True)
    ts_utc = pd.to_datetime(df["timestamp"], utc=True)
    ts_secs = [int(t.timestamp()) for t in ts_utc]
    entry_idx = max(0, min(len(df) - 1, bisect_right(ts_secs, int(drawing.entry_ts)) - 1))

    eff_spread = spec.default_spread_pips if spread_pips is None else float(spread_pips)
    eff_comm = spec.default_commission_per_lot if commission_per_lot is None else float(commission_per_lot)
    lots = float(metrics["lots"])
    slip_price = spec.pips_to_price_diff(slippage_pips)

    fill_entry = (
        drawing.entry_price + slip_price
        if drawing.direction == "long"
        else drawing.entry_price - slip_price
    )
    sl = float(drawing.stop_loss)
    tp = float(drawing.take_profit)

    exit_idx = len(df) - 1
    exit_price = float(df["close"].iloc[exit_idx])
    exit_reason = "end_of_window"

    for i in range(entry_idx + 1, len(df)):
        hi = float(df["high"].iloc[i])
        lo = float(df["low"].iloc[i])
        if drawing.direction == "long":
            hit_sl = lo <= sl
            hit_tp = hi >= tp
        else:
            hit_sl = hi >= sl
            hit_tp = lo <= tp

        # Conservative SL-first tie-break if both hit in same bar
        if hit_sl:
            exit_idx = i
            exit_price = sl
            exit_reason = "stop_loss"
            break
        if hit_tp:
            exit_idx = i
            exit_price = tp
            exit_reason = "take_profit"
            break

    spread_cost = calculate_spread_cost(spec, eff_spread, lots, price=fill_entry, account_currency=drawing.account_currency)
    comm_cost = calculate_commission(eff_comm, lots)
    slip_cost = abs(spec.value_per_price_move(slip_price, lots, price=fill_entry, account_currency=drawing.account_currency))
    total_costs = round(spread_cost + comm_cost + slip_cost, 2)

    pnl = calculate_pnl(
        spec=spec,
        direction=drawing.direction,
        entry_price=fill_entry,
        exit_price=exit_price,
        lots=lots,
        commission=total_costs,
        initial_risk=float(metrics["risk_amount"]),
        account_currency=drawing.account_currency,
    )

    sess_df = tag_trading_sessions(ts_utc.iloc[[entry_idx]])
    session_name = str(sess_df["primary_session"].iloc[0]) if not sess_df.empty else "Unknown"
    ent_iso = ts_utc.iloc[entry_idx].isoformat()
    ex_iso = ts_utc.iloc[exit_idx].isoformat()
    trade_id = f"tr_draw_{uuid.uuid4().hex[:8]}"
    bt_id = f"bt_draw_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    closed = ClosedTrade(
        trade_id=trade_id,
        symbol=spec.symbol,
        timeframe=timeframe.lower(),
        direction=drawing.direction,
        entry_time_utc=ent_iso,
        entry_price=round(fill_entry, spec.price_decimals),
        exit_time_utc=ex_iso,
        exit_price=round(exit_price, spec.price_decimals),
        position_size_lots=lots,
        stop_loss=round(sl, spec.price_decimals),
        take_profit=round(tp, spec.price_decimals),
        initial_risk_usd=float(metrics["risk_amount"]),
        gross_pnl_usd=round(pnl.gross_pnl, 2),
        net_pnl_usd=round(pnl.net_pnl, 2),
        r_multiple=round(pnl.net_pnl / float(metrics["risk_amount"]), 3) if metrics["risk_amount"] > 0 else 0.0,
        trading_costs_usd=total_costs,
        spread_cost_usd=round(spread_cost, 2),
        commission_usd=round(comm_cost, 2),
        slippage_cost_usd=round(slip_cost, 2),
        entry_reason=f"Manual {drawing.direction.upper()} Position Tool ({drawing.drawing_id})",
        exit_reason=exit_reason,
        resolution_method="conservative_sl_first",
        duration_bars=max(1, exit_idx - entry_idx),
        session_name=session_name,
    )

    final_eq = round(float(drawing.account_balance) + pnl.net_pnl, 2)
    dd_usd = max(0.0, float(drawing.account_balance) - final_eq)
    dd_pct = round((dd_usd / float(drawing.account_balance)) * 100.0, 4) if drawing.account_balance > 0 else 0.0
    eq_curve = pd.DataFrame(
        [
            {"timestamp": ent_iso, "balance": float(drawing.account_balance), "equity": float(drawing.account_balance), "drawdown_usd": 0.0, "drawdown_pct": 0.0},
            {"timestamp": ex_iso, "balance": final_eq, "equity": final_eq, "drawdown_usd": round(dd_usd, 2), "drawdown_pct": dd_pct},
        ]
    )
    analytics = compute_performance_analytics([closed], eq_curve, float(drawing.account_balance))
    strat_spec = StrategySpec(
        strategy_id=f"position_tool_{drawing.direction}",
        name=drawing.label or f"Position Tool ({drawing.direction.upper()})",
        creation_method="position_tool",
        symbol=spec.symbol,
        timeframe=timeframe.lower(),
    )
    exec_cfg = ExecutionConfig(
        spread_pips=eff_spread,
        commission_per_lot=eff_comm,
        slippage_pips=slippage_pips,
    )
    return BacktestResult(
        backtest_id=bt_id,
        strategy=strat_spec,
        instrument_spec=spec,
        execution_config=exec_cfg,
        initial_balance=float(drawing.account_balance),
        dataset_id=f"{spec.symbol}_{timeframe.lower()}",
        dataset_start_utc=ts_utc.iloc[0].isoformat(),
        dataset_end_utc=ts_utc.iloc[-1].isoformat(),
        price_side="BID",
        trades=[closed],
        equity_curve=eq_curve,
        analytics=analytics,
        manifest={
            "source_drawing_id": drawing.drawing_id,
            "instrument_spec": spec.to_dict(),
            "execution_assumptions": {
                "spread_pips": eff_spread,
                "commission_per_lot": eff_comm,
                "slippage_pips": slippage_pips,
            },
            "backtest_config": {
                "initial_balance": float(drawing.account_balance),
                "risk_pct": float(drawing.risk_pct),
                "lots": lots,
            },
            "software_version": APP_VERSION,
        },
    )
