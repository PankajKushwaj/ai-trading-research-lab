from __future__ import annotations

import uuid
from typing import Any

from src.core.risk_manager import RiskConfig
from src.strategy.schema import ConditionGroup, ConditionRule, StrategySpec, TradeManagementSpec

AVAILABLE_OPERANDS: list[tuple[str, str]] = [
    ("close", "Close Price"),
    ("open", "Open Price"),
    ("high", "High Price"),
    ("low", "Low Price"),
    ("ema_20", "EMA (20)"),
    ("ema_50", "EMA (50)"),
    ("ema_200", "EMA (200)"),
    ("sma_20", "SMA (20)"),
    ("sma_50", "SMA (50)"),
    ("sma_200", "SMA (200)"),
    ("rsi", "RSI (14)"),
    ("macd", "MACD Line"),
    ("macd_signal", "MACD Signal"),
    ("macd_hist", "MACD Histogram"),
    ("atr", "ATR (14)"),
    ("bb_upper", "Bollinger Upper"),
    ("bb_mid", "Bollinger Mid"),
    ("bb_lower", "Bollinger Lower"),
    ("pdh", "Previous Day High (PDH)"),
    ("pdl", "Previous Day Low (PDL)"),
    ("pwh", "Previous Week High (PWH)"),
    ("pwl", "Previous Week Low (PWL)"),
    ("swing_high", "Confirmed Swing High"),
    ("swing_low", "Confirmed Swing Low"),
    ("sr_support", "Support Level"),
    ("sr_resistance", "Resistance Level"),
    ("bullish_engulfing", "Candlestick: Bullish Engulfing"),
    ("bearish_engulfing", "Candlestick: Bearish Engulfing"),
    ("bullish_pinbar", "Candlestick: Bullish Pin Bar"),
    ("bearish_pinbar", "Candlestick: Bearish Pin Bar"),
    ("sweep_pdl_bull", "Liquidity Sweep: PDL Bullish Reclaim"),
    ("sweep_pdh_bear", "Liquidity Sweep: PDH Bearish Reclaim"),
    ("sweep_swing_low_bull", "Liquidity Sweep: Swing Low Reclaim"),
    ("sweep_swing_high_bear", "Liquidity Sweep: Swing High Reclaim"),
    ("bos_bull", "Structure: Bullish BOS"),
    ("bos_bear", "Structure: Bearish BOS"),
    ("choch_bull", "Structure: Bullish CHOCH"),
    ("choch_bear", "Structure: Bearish CHOCH"),
    ("fvg_bull", "Fair Value Gap: Bullish Formed"),
    ("fvg_bear", "Fair Value Gap: Bearish Formed"),
    ("in_bull_fvg", "Fair Value Gap: Inside Bullish FVG"),
    ("in_bear_fvg", "Fair Value Gap: Inside Bearish FVG"),
    ("in_bull_ob", "Order Block: Inside Bullish OB"),
    ("in_bear_ob", "Order Block: Inside Bearish OB"),
    ("near_support", "S/R: Near Confirmed Support"),
    ("near_resistance", "S/R: Near Confirmed Resistance"),
    ("in_london", "Session: London"),
    ("in_new_york", "Session: New York"),
    ("in_tokyo", "Session: Tokyo"),
    ("in_sydney", "Session: Sydney"),
    ("is_london_ny_overlap", "Session: London-NY Overlap"),
]

AVAILABLE_OPERATORS: list[str] = [
    ">",
    "<",
    ">=",
    "<=",
    "==",
    "cross_above",
    "cross_below",
    "is_true",
    "is_false",
]


def _format_group(group: ConditionGroup) -> str:
    if not group.rules:
        return "None"
    op_words = {
        ">": "is above",
        "<": "is below",
        ">=": "is at or above",
        "<=": "is at or below",
        "==": "equals",
        "cross_above": "crosses above",
        "cross_below": "crosses below",
        "is_true": "is TRUE",
        "is_false": "is FALSE",
    }
    labels = dict(AVAILABLE_OPERANDS)
    parts: list[str] = []
    for r in group.rules:
        tf_prefix = f"[{r.timeframe.upper()}] " if r.timeframe else ""
        left_lbl = labels.get(r.left, r.left)
        op_lbl = op_words.get(r.operator, r.operator)
        if r.operator in ("is_true", "is_false"):
            parts.append(f"{tf_prefix}{left_lbl} {op_lbl}")
        else:
            right_lbl = labels.get(str(r.right), str(r.right))
            parts.append(f"{tf_prefix}{left_lbl} {op_lbl} {right_lbl}")
    joiner = f" {group.logic.upper()} "
    return joiner.join(parts)


def explain_strategy_human(spec: StrategySpec) -> str:
    """Produce a clear plain-English explanation of any unified StrategySpec."""
    sessions = ", ".join(spec.risk.allowed_sessions) if spec.risk.allowed_sessions else "All trading sessions"
    htf = ", ".join(tf.upper() for tf in spec.higher_timeframes) if spec.higher_timeframes else "None"
    tm = spec.trade_management
    tm_parts = []
    if tm.breakeven_r:
        tm_parts.append(f"move stop to break-even (+{tm.breakeven_offset_pips}p) at {tm.breakeven_r}R")
    if tm.partial_close_r and tm.partial_close_pct > 0:
        tm_parts.append(f"close {tm.partial_close_pct*100:.0f}% partial profit at {tm.partial_close_r}R")
    if tm.trailing_mode != "none" and tm.trailing_value > 0:
        tm_parts.append(f"trail stop via {tm.trailing_mode.upper()} ({tm.trailing_value})")
    tm_text = "; ".join(tm_parts) if tm_parts else "Static SL/TP (no BE/trailing/partial)"

    lines = [
        f"**Strategy:** {spec.name} (v{spec.version}, method=`{spec.creation_method}`)",
        f"**Market & Timeframe:** `{spec.symbol}` on `{spec.timeframe.upper()}` (HTF confirmation: `{htf}`)",
        f"**Long Entry ({spec.long_entry.logic}):** {_format_group(spec.long_entry)}",
        f"**Short Entry ({spec.short_entry.logic}):** {_format_group(spec.short_entry)}",
        f"**Long Exit ({spec.long_exit.logic}):** {_format_group(spec.long_exit)}",
        f"**Short Exit ({spec.short_exit.logic}):** {_format_group(spec.short_exit)}",
        f"**Order Execution:** `{spec.order_type.upper()}` (offset={spec.order_offset_pips} pips, expiry={spec.order_expiry_bars} bars)",
        f"**Stop Loss & Take Profit:** SL=`{spec.sl_mode}` ({spec.sl_value}), TP=`{spec.tp_mode}` ({spec.tp_value})",
        f"**Trade Management:** {tm_text}",
        f"**Risk & Limits:** {spec.risk.risk_mode} = `{spec.risk.risk_value}`, max {spec.risk.max_trades_per_day} trades/day, max {spec.risk.max_open_positions} open positions, allowed: {sessions}",
    ]
    return "\n\n".join(lines)


def build_visual_strategy_spec(
    name: str,
    symbol: str,
    timeframe: str,
    long_rules: list[dict[str, Any]],
    short_rules: list[dict[str, Any]],
    long_logic: str = "AND",
    short_logic: str = "AND",
    long_exit_rules: list[dict[str, Any]] | None = None,
    short_exit_rules: list[dict[str, Any]] | None = None,
    long_exit_logic: str = "AND",
    short_exit_logic: str = "AND",
    order_type: str = "market",
    order_offset_pips: float = 0.0,
    sl_mode: str = "atr_multiple",
    sl_value: float = 1.5,
    tp_mode: str = "rr_multiple",
    tp_value: float = 2.5,
    risk_mode: str = "percent",
    risk_value: float = 1.0,
    allowed_sessions: tuple[str, ...] = (),
    max_trades_per_day: int = 5,
    max_open_positions: int = 1,
    breakeven_r: float | None = None,
    trailing_mode: str = "none",
    trailing_value: float = 0.0,
    partial_close_r: float | None = None,
    partial_close_pct: float = 0.0,
    strategy_id: str | None = None,
    version: int = 1,
) -> StrategySpec:
    """Construct and validate a unified StrategySpec from Visual Builder UI dicts."""
    if not name.strip():
        raise ValueError("Strategy name is required.")
    if not long_rules and not short_rules:
        raise ValueError("Define at least one Long or Short entry condition.")

    htfs: set[str] = set()

    def _to_group(raw_list: list[dict[str, Any]] | None, logic: str) -> ConditionGroup:
        rules: list[ConditionRule] = []
        for item in raw_list or []:
            tf = item.get("timeframe")
            if tf and str(tf).lower() not in ("", "current", "none"):
                tf_norm = str(tf).strip().lower()
                htfs.add(tf_norm)
            else:
                tf_norm = None
            right_val = item.get("right")
            if isinstance(right_val, str):
                try:
                    right_val = float(right_val)
                except ValueError:
                    pass
            rules.append(
                ConditionRule(
                    left=str(item["left"]).strip(),
                    operator=str(item["operator"]).strip(),
                    right=right_val,
                    timeframe=tf_norm,
                )
            )
        return ConditionGroup(logic=logic.upper(), rules=tuple(rules))

    long_grp = _to_group(long_rules, long_logic)
    short_grp = _to_group(short_rules, short_logic)
    long_ex_grp = _to_group(long_exit_rules, long_exit_logic)
    short_ex_grp = _to_group(short_exit_rules, short_exit_logic)

    spec = StrategySpec(
        strategy_id=strategy_id or f"VIS-{uuid.uuid4().hex[:8]}",
        name=name.strip(),
        version=version,
        creation_method="visual",
        symbol=symbol.upper(),
        timeframe=timeframe.lower(),
        higher_timeframes=tuple(sorted(htfs)),
        strategy_type="declarative",
        long_entry=long_grp,
        short_entry=short_grp,
        long_exit=long_ex_grp,
        short_exit=short_ex_grp,
        order_type=order_type,
        order_offset_pips=float(order_offset_pips),
        sl_mode=sl_mode,
        sl_value=float(sl_value),
        tp_mode=tp_mode,
        tp_value=float(tp_value),
        trade_management=TradeManagementSpec(
            breakeven_r=breakeven_r if breakeven_r and breakeven_r > 0 else None,
            trailing_mode=trailing_mode,
            trailing_value=float(trailing_value),
            partial_close_r=partial_close_r if partial_close_r and partial_close_r > 0 else None,
            partial_close_pct=float(partial_close_pct),
        ),
        risk=RiskConfig(
            risk_mode=risk_mode,
            risk_value=float(risk_value),
            max_open_positions=int(max_open_positions),
            max_trades_per_day=int(max_trades_per_day),
            allowed_sessions=tuple(allowed_sessions),
        ),
    )
    return StrategySpec(
        **{**spec.__dict__, "description": explain_strategy_human(spec)}
    )
