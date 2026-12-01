from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.core.instrument_specs import InstrumentSpec
from src.core.risk_manager import RiskConfig
from src.data.timeframe_manager import synchronize_higher_timeframe
from src.strategy.indicators import enrich_market_data
from src.strategy.python_runner import compile_and_run_python_strategy
from src.strategy.schema import ConditionGroup, ConditionRule, StrategySpec
from src.strategy.xauusd_sma_strategy import build_xauusd_sma_20_80_spec


@dataclass(frozen=True)
class StrategySignal:
    """Causal signal emitted on bar `bar_index` close for next-bar execution."""

    bar_index: int
    direction: str  # 'long' | 'short'
    stop_loss: float
    take_profit: float | None
    order_price: float | None  # None for market orders (filled at next open)
    reason: str
    order_type: str | None = None  # Optional per-signal override ('market' | 'limit' | 'stop')
    order_expiry_bars: int | None = None  # Number of subsequent complete candles valid
    lots: float | None = None


def _resolve_operand(df: pd.DataFrame, operand: str | float | bool | None, timeframe: str | None) -> pd.Series | float | bool:
    if isinstance(operand, (int, float, bool)) or operand is None:
        return operand
    key = str(operand).strip()
    if timeframe:
        prefixed = f"{timeframe.strip().lower()}_{key}"
        if prefixed in df.columns:
            return df[prefixed]
    if key in df.columns:
        return df[key]
    try:
        return float(key)
    except ValueError as exc:
        raise KeyError(f"Unknown condition operand '{operand}' in market dataframe.") from exc


def _eval_rule(df: pd.DataFrame, rule: ConditionRule) -> pd.Series:
    left = _resolve_operand(df, rule.left, rule.timeframe)
    if not isinstance(left, pd.Series):
        left = pd.Series(left, index=df.index)

    op = rule.operator.strip().lower()
    if op == "is_true":
        return left.astype(bool).fillna(False)
    if op == "is_false":
        return (~left.astype(bool)).fillna(False)

    right = _resolve_operand(df, rule.right, rule.timeframe)
    if op == ">":
        return (left > right).fillna(False)
    if op == "<":
        return (left < right).fillna(False)
    if op == ">=":
        return (left >= right).fillna(False)
    if op == "<=":
        return (left <= right).fillna(False)
    if op == "==":
        return (left == right).fillna(False)
    if op == "cross_above":
        prev_l = left.shift(1)
        prev_r = right.shift(1) if isinstance(right, pd.Series) else right
        return ((prev_l <= prev_r) & (left > right)).fillna(False)
    if op == "cross_below":
        prev_l = left.shift(1)
        prev_r = right.shift(1) if isinstance(right, pd.Series) else right
        return ((prev_l >= prev_r) & (left < right)).fillna(False)

    raise ValueError(f"Unsupported condition operator '{rule.operator}'.")


def evaluate_condition_group(df: pd.DataFrame, group: ConditionGroup) -> pd.Series:
    """Evaluate an AND/OR ConditionGroup across dataframe rows."""
    if not group.rules:
        return pd.Series(False, index=df.index)
    masks = [_eval_rule(df, r) for r in group.rules]
    logic = group.logic.strip().upper()
    combined = masks[0]
    for m in masks[1:]:
        combined = (combined & m) if logic == "AND" else (combined | m)
    return combined.fillna(False)


def compute_sl_tp_for_bar(
    spec_inst: InstrumentSpec,
    strat: StrategySpec,
    row: pd.Series,
    direction: str,
    ref_entry: float,
    sweep_extreme: float | None = None,
) -> tuple[float, float | None]:
    """Resolve stop-loss and take-profit prices strictly from closed bar state."""
    is_long = direction == "long"
    atr_val = float(row.get("atr", np.nan))
    sl_mode = strat.sl_mode.strip().lower()
    sl_val = float(strat.sl_value)

    if sl_mode == "fixed_pips":
        sl_dist = spec_inst.pips_to_price_diff(sl_val)
        sl = ref_entry - sl_dist if is_long else ref_entry + sl_dist
    elif sl_mode == "atr_multiple":
        if np.isnan(atr_val) or atr_val <= 0:
            raise ValueError("ATR is unavailable on this bar for ATR stop loss.")
        sl_dist = atr_val * sl_val
        sl = ref_entry - sl_dist if is_long else ref_entry + sl_dist
    elif sl_mode == "swing":
        buffer_px = spec_inst.pips_to_price_diff(sl_val)
        swing_px = float(row.get("swing_low" if is_long else "swing_high", np.nan))
        if np.isnan(swing_px):
            raise ValueError("Confirmed swing level unavailable for swing stop loss.")
        sl = swing_px - buffer_px if is_long else swing_px + buffer_px
    elif sl_mode == "sweep_extreme":
        buffer_px = spec_inst.pips_to_price_diff(sl_val)
        base_px = sweep_extreme if sweep_extreme is not None else float(row["low"] if is_long else row["high"])
        sl = base_px - buffer_px if is_long else base_px + buffer_px
    else:
        raise ValueError(f"Unsupported sl_mode '{strat.sl_mode}'.")

    # Ensure SL sits strictly on the protective side of ref_entry
    min_dist = spec_inst.point_size * 5
    if is_long and sl >= ref_entry - min_dist:
        sl = ref_entry - max(min_dist, spec_inst.pips_to_price_diff(5.0))
    elif not is_long and sl <= ref_entry + min_dist:
        sl = ref_entry + max(min_dist, spec_inst.pips_to_price_diff(5.0))

    risk_dist = abs(ref_entry - sl)
    tp_mode = strat.tp_mode.strip().lower()
    tp_val = float(strat.tp_value)
    tp: float | None
    if tp_mode == "rr_multiple":
        tp = ref_entry + risk_dist * tp_val if is_long else ref_entry - risk_dist * tp_val
    elif tp_mode == "fixed_pips":
        tp_dist = spec_inst.pips_to_price_diff(tp_val)
        tp = ref_entry + tp_dist if is_long else ref_entry - tp_dist
    elif tp_mode == "atr_multiple":
        if np.isnan(atr_val) or atr_val <= 0:
            raise ValueError("ATR unavailable for ATR take profit.")
        tp_dist = atr_val * tp_val
        tp = ref_entry + tp_dist if is_long else ref_entry - tp_dist
    elif tp_mode == "none":
        tp = None
    else:
        raise ValueError(f"Unsupported tp_mode '{strat.tp_mode}'.")

    return spec_inst.round_price(sl), (spec_inst.round_price(tp) if tp is not None else None)


def generate_strategy_signals(
    df: pd.DataFrame,
    strat: StrategySpec,
    inst_spec: InstrumentSpec,
    htf_data: Mapping[str, pd.DataFrame] | None = None,
    prepared: bool = False,
) -> tuple[pd.DataFrame, list[StrategySignal], pd.Series, pd.Series]:
    """Prepare causal features and generate non-look-ahead signals per closed bar.

    Returns (enriched_df, signals_list, long_exit_mask, short_exit_mask).
    """
    params = strat.params
    enriched = (
        df.copy()
        if prepared
        else enrich_market_data(
            df,
            ema_fast=int(params.get("ema_fast", 20)),
            ema_slow=int(params.get("ema_slow", 50)),
            ema_trend=int(params.get("ema_trend", 200)),
            rsi_period=int(params.get("rsi_period", 14)),
            atr_period=int(params.get("atr_period", 14)),
            swing_left=int(params.get("swing_left", 3)),
            swing_right=int(params.get("swing_right", 3)),
            rollover=str(params.get("rollover", "ny_close")),
        )
    )

    # Zero-look-ahead higher-timeframe alignment when MTF confirmation is configured
    if htf_data:
        for htf_tf, htf_df in htf_data.items():
            if htf_df is None or htf_df.empty:
                continue
            htf_enriched = enrich_market_data(htf_df, rollover=str(params.get("rollover", "ny_close")))
            sync_cols = [
                c
                for c in (
                    "open", "high", "low", "close", "ema_20", "ema_50", "ema_200",
                    "sma_20", "sma_50", "sma_200", "rsi", "atr", "macd", "macd_signal",
                    "pdh", "pdl", "pwh", "pwl", "bos_bull", "bos_bear", "choch_bull", "choch_bear",
                    "structure_trend", "sweep_pdl_bull", "sweep_pdh_bear",
                )
                if c in htf_enriched.columns
            ]
            enriched = synchronize_higher_timeframe(
                enriched,
                htf_enriched,
                htf_timeframe=htf_tf,
                columns=sync_cols,
                prefix=f"{htf_tf.lower()}_",
            )

    signals: list[StrategySignal] = []
    long_exit = evaluate_condition_group(enriched, strat.long_exit)
    short_exit = evaluate_condition_group(enriched, strat.short_exit)

    stype = strat.strategy_type.strip().lower()
    if stype == "python_callable":
        if not strat.python_code:
            raise ValueError("Python strategy requires `python_code`.")
        enriched, raw_sigs, py_long_ex, py_short_ex = compile_and_run_python_strategy(
            code=strat.python_code,
            df=enriched,
            strat=strat,
            inst_spec=inst_spec,
        )
        for rs in raw_sigs:
            signals.append(
                StrategySignal(
                    bar_index=int(rs["bar_index"]),
                    direction=str(rs["direction"]),
                    stop_loss=inst_spec.round_price(float(rs["stop_loss"])),
                    take_profit=inst_spec.round_price(float(rs["take_profit"]))
                    if rs.get("take_profit") is not None
                    else None,
                    order_price=inst_spec.round_price(float(rs["order_price"]))
                    if rs.get("order_price") is not None
                    else None,
                    reason=str(rs.get("reason", strat.name)),
                    order_type=str(rs["order_type"]).lower() if rs.get("order_type") else None,
                    order_expiry_bars=int(rs["expiry_bars"]) if rs.get("expiry_bars") is not None else None,
                    lots=float(rs["lots"]) if rs.get("lots") is not None else None,
                )
            )
        long_exit = long_exit | py_long_ex
        short_exit = short_exit | py_short_ex
        return enriched, signals, long_exit, short_exit
    if stype == "declarative":
        long_mask = evaluate_condition_group(enriched, strat.long_entry)
        short_mask = evaluate_condition_group(enriched, strat.short_entry)
        for idx in np.where(long_mask | short_mask)[0]:
            row = enriched.iloc[idx]
            if np.isnan(row["atr"]) and strat.sl_mode == "atr_multiple":
                continue
            direction = "long" if bool(long_mask.iloc[idx]) else "short"
            ref_entry = float(row["close"])
            sl, tp = compute_sl_tp_for_bar(inst_spec, strat, row, direction, ref_entry)
            order_px = None
            if strat.order_type == "limit":
                delta = inst_spec.pips_to_price_diff(strat.order_offset_pips)
                order_px = inst_spec.round_price(ref_entry - delta if direction == "long" else ref_entry + delta)
            elif strat.order_type == "stop":
                delta = inst_spec.pips_to_price_diff(strat.order_offset_pips)
                order_px = inst_spec.round_price(ref_entry + delta if direction == "long" else ref_entry - delta)
            signals.append(
                StrategySignal(
                    bar_index=int(idx),
                    direction=direction,
                    stop_loss=sl,
                    take_profit=tp,
                    order_price=order_px,
                    reason=f"{strat.name} declarative {direction} condition",
                )
            )

    elif stype == "preset_ema_cross":
        fast_col = "ema_fast"
        slow_col = "ema_slow"
        cross_up = (enriched[fast_col].shift(1) <= enriched[slow_col].shift(1)) & (enriched[fast_col] > enriched[slow_col])
        cross_dn = (enriched[fast_col].shift(1) >= enriched[slow_col].shift(1)) & (enriched[fast_col] < enriched[slow_col])
        for idx in np.where(cross_up | cross_dn)[0]:
            row = enriched.iloc[idx]
            if np.isnan(row["atr"]):
                continue
            direction = "long" if bool(cross_up.iloc[idx]) else "short"
            sl, tp = compute_sl_tp_for_bar(inst_spec, strat, row, direction, float(row["close"]))
            signals.append(
                StrategySignal(
                    bar_index=int(idx),
                    direction=direction,
                    stop_loss=sl,
                    take_profit=tp,
                    order_price=None,
                    reason=f"EMA({params.get('ema_fast', 20)}/{params.get('ema_slow', 50)}) {direction} crossover",
                )
            )

    elif stype == "preset_rsi_reversion":
        oversold = float(params.get("rsi_oversold", 30.0))
        overbought = float(params.get("rsi_overbought", 70.0))
        use_trend = bool(params.get("use_trend_filter", True))
        long_cond = (enriched["rsi"].shift(1) <= oversold) & (enriched["rsi"] > oversold)
        short_cond = (enriched["rsi"].shift(1) >= overbought) & (enriched["rsi"] < overbought)
        if use_trend:
            long_cond = long_cond & (enriched["close"] > enriched["ema_trend"])
            short_cond = short_cond & (enriched["close"] < enriched["ema_trend"])
        for idx in np.where(long_cond | short_cond)[0]:
            row = enriched.iloc[idx]
            if np.isnan(row["atr"]):
                continue
            direction = "long" if bool(long_cond.iloc[idx]) else "short"
            sl, tp = compute_sl_tp_for_bar(inst_spec, strat, row, direction, float(row["close"]))
            signals.append(
                StrategySignal(
                    bar_index=int(idx),
                    direction=direction,
                    stop_loss=sl,
                    take_profit=tp,
                    order_price=None,
                    reason=f"RSI({params.get('rsi_period', 14)}) {direction} mean-reversion cross",
                )
            )

    elif stype == "preset_pdh_pdl_sweep":
        confirm_window = int(params.get("confirm_window_bars", 12))
        require_bos = bool(params.get("require_bos", True))
        last_pdl_sweep_idx = -10_000
        last_pdl_extreme = np.nan
        last_pdh_sweep_idx = -10_000
        last_pdh_extreme = np.nan

        for idx in range(len(enriched)):
            row = enriched.iloc[idx]
            if bool(row["sweep_pdl_bull"]):
                last_pdl_sweep_idx = idx
                last_pdl_extreme = float(row["low"])
            if bool(row["sweep_pdh_bear"]):
                last_pdh_sweep_idx = idx
                last_pdh_extreme = float(row["high"])

            if np.isnan(row["atr"]):
                continue

            bull_ready = (idx - last_pdl_sweep_idx) <= confirm_window and not np.isnan(last_pdl_extreme)
            bear_ready = (idx - last_pdh_sweep_idx) <= confirm_window and not np.isnan(last_pdh_extreme)

            bull_trigger = (bool(row["bos_bull"]) or bool(row["choch_bull"])) if require_bos else bool(row["sweep_pdl_bull"])
            bear_trigger = (bool(row["bos_bear"]) or bool(row["choch_bear"])) if require_bos else bool(row["sweep_pdh_bear"])

            if bull_ready and bull_trigger:
                sl, tp = compute_sl_tp_for_bar(
                    inst_spec, strat, row, "long", float(row["close"]), sweep_extreme=last_pdl_extreme
                )
                signals.append(
                    StrategySignal(
                        bar_index=idx,
                        direction="long",
                        stop_loss=sl,
                        take_profit=tp,
                        order_price=None,
                        reason="PDL liquidity sweep + bullish BOS/CHOCH confirmation",
                    )
                )
                last_pdl_sweep_idx = -10_000
            elif bear_ready and bear_trigger:
                sl, tp = compute_sl_tp_for_bar(
                    inst_spec, strat, row, "short", float(row["close"]), sweep_extreme=last_pdh_extreme
                )
                signals.append(
                    StrategySignal(
                        bar_index=idx,
                        direction="short",
                        stop_loss=sl,
                        take_profit=tp,
                        order_price=None,
                        reason="PDH liquidity sweep + bearish BOS/CHOCH confirmation",
                    )
                )
                last_pdh_sweep_idx = -10_000
    else:
        raise ValueError(f"Unsupported strategy_type '{strat.strategy_type}'.")

    return enriched, signals, long_exit, short_exit


def get_builtin_presets(symbol: str = "XAUUSD", timeframe: str = "m15") -> dict[str, StrategySpec]:
    """Return ready-to-run Phase 3 strategy presets covering Gold and FX."""
    return {
        "PDH/PDL Sweep + Structure Confirmation": StrategySpec(
            strategy_id="preset_pdh_pdl_sweep",
            name="PDH/PDL Sweep + Structure Confirmation",
            version=1,
            creation_method="preset",
            description=(
                "Enters long after price sweeps Previous Day Low (NY close), closes back above PDL, "
                "and confirms bullish BOS/CHOCH (symmetric for PDH shorts)."
            ),
            symbol=symbol,
            timeframe=timeframe,
            strategy_type="preset_pdh_pdl_sweep",
            params={"confirm_window_bars": 12, "require_bos": True, "swing_left": 3, "swing_right": 3},
            sl_mode="sweep_extreme",
            sl_value=5.0,  # 5 pips buffer beyond sweep extreme
            tp_mode="rr_multiple",
            tp_value=3.0,
            risk=RiskConfig(risk_mode="percent", risk_value=1.0, max_open_positions=1, max_trades_per_day=3),
        ),
        "EMA 20/50 Crossover + ATR Risk": StrategySpec(
            strategy_id="preset_ema_cross",
            name="EMA 20/50 Crossover + ATR Risk",
            version=1,
            creation_method="preset",
            description="Trend-following EMA(20)/EMA(50) crossover with 1.5x ATR stop loss and 1:2.5 RR.",
            symbol=symbol,
            timeframe=timeframe,
            strategy_type="preset_ema_cross",
            params={"ema_fast": 20, "ema_slow": 50, "atr_period": 14},
            sl_mode="atr_multiple",
            sl_value=1.5,
            tp_mode="rr_multiple",
            tp_value=2.5,
            risk=RiskConfig(risk_mode="percent", risk_value=1.0, max_open_positions=1, max_trades_per_day=5),
        ),
        "RSI(14) Mean Reversion + EMA(200) Filter": StrategySpec(
            strategy_id="preset_rsi_reversion",
            name="RSI(14) Mean Reversion + EMA(200) Filter",
            version=1,
            creation_method="preset",
            description="Buys RSI crossing back above 30 in uptrend (close > EMA200); shorts below 70 in downtrend.",
            symbol=symbol,
            timeframe=timeframe,
            strategy_type="preset_rsi_reversion",
            params={"rsi_period": 14, "rsi_oversold": 30.0, "rsi_overbought": 70.0, "ema_trend": 200, "use_trend_filter": True},
            sl_mode="atr_multiple",
            sl_value=1.5,
            tp_mode="rr_multiple",
            tp_value=2.0,
            risk=RiskConfig(risk_mode="percent", risk_value=1.0, max_open_positions=1, max_trades_per_day=5),
        ),
        "XAUUSD SMA 20/80 Stop Breakout": build_xauusd_sma_20_80_spec(
            symbol=symbol,
            timeframe=timeframe,
        ),
    }
