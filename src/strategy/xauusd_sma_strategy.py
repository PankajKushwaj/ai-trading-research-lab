from __future__ import annotations

from src.core.risk_manager import RiskConfig
from src.strategy.schema import StrategySpec

XAUUSD_SMA_20_80_CODE = '''"""
XAUUSD 30M SMA 20/80 Breakout Strategy (RestrictedPython Sandbox Compatible)
Available pre-loaded globals: `np`, `pd`, `math`, `ind`.
"""


def compute_indicators(df, params):
    fast_len = int(params.get("fast_sma", 20))
    slow_len = int(params.get("slow_sma", 80))
    df["sma_20"] = ind.sma(df["close"], fast_len)
    df["sma_80"] = ind.sma(df["close"], slow_len)
    return df


def on_bar(ctx, state):
    state.setdefault("last_bar_index", -1)
    state.setdefault("pending_order", None)
    state.setdefault("position", None)
    state.setdefault("equity", 10000.0)
    state.setdefault("pip_size", 0.01)
    state.setdefault("entry_offset_pips", 20.0)
    state.setdefault("sl_offset_pips", 10.0)
    state.setdefault("pending_expiry_bars", 2)
    state.setdefault("risk_pct", 0.01)
    state.setdefault("contract_size", 100.0)

    # Prevent duplicate processing / duplicate orders on repeated on_bar calls
    if ctx.index <= state["last_bar_index"]:
        return
    state["last_bar_index"] = ctx.index

    # Need at least 2 candles and valid SMA20 / SMA80
    if ctx.index < 79:
        return

    sma20 = float(ctx.get("sma_20", 0))
    sma80 = float(ctx.get("sma_80", 0))
    if math.isnan(sma20) or math.isnan(sma80):
        return

    o0 = float(ctx.get("open", 0))
    h0 = float(ctx.get("high", 0))
    l0 = float(ctx.get("low", 0))
    c0 = float(ctx.get("close", 0))

    o1 = float(ctx.get("open", 1))
    h1 = float(ctx.get("high", 1))
    l1 = float(ctx.get("low", 1))
    c1 = float(ctx.get("close", 1))

    if any(math.isnan(v) for v in (o0, h0, l0, c0, o1, h1, l1, c1)):
        return

    contract_size = float(state["contract_size"])

    # 1. Manage pending order on this completed candle
    po = state["pending_order"]
    if po is not None:
        filled = False
        if po["direction"] == "long" and h0 >= po["order_price"]:
            filled = True
        elif po["direction"] == "short" and l0 <= po["order_price"]:
            filled = True

        if filled:
            # Conservative same-candle entry & SL handling
            if po["direction"] == "long" and l0 <= po["stop_loss"]:
                state["equity"] = state["equity"] - po["risk_amount"]
                state["pending_order"] = None
                state["position"] = None
            elif po["direction"] == "short" and h0 >= po["stop_loss"]:
                state["equity"] = state["equity"] - po["risk_amount"]
                state["pending_order"] = None
                state["position"] = None
            else:
                state["position"] = {
                    "direction": po["direction"],
                    "entry_price": po["order_price"],
                    "stop_loss": po["stop_loss"],
                    "lots": po["lots"],
                    "risk_amount": po["risk_amount"],
                    "entry_bar": ctx.index,
                }
                state["pending_order"] = None
        else:
            waited = int(po["candles_waited"]) + 1
            if waited >= int(state["pending_expiry_bars"]):
                ctx.cancel_pending()
                state["pending_order"] = None
            else:
                po["candles_waited"] = waited

    # 2. Manage open position on this completed candle
    pos = state["position"]
    if pos is not None and ctx.index > pos["entry_bar"]:
        if pos["direction"] == "long":
            if l0 <= pos["stop_loss"]:
                pnl = (pos["stop_loss"] - pos["entry_price"]) * contract_size * pos["lots"]
                state["equity"] = state["equity"] + pnl
                state["position"] = None
            elif c0 < sma20:
                pnl = (c0 - pos["entry_price"]) * contract_size * pos["lots"]
                state["equity"] = state["equity"] + pnl
                ctx.close_position("long")
                state["position"] = None
        else:
            if h0 >= pos["stop_loss"]:
                pnl = (pos["entry_price"] - pos["stop_loss"]) * contract_size * pos["lots"]
                state["equity"] = state["equity"] + pnl
                state["position"] = None
            elif c0 > sma20:
                pnl = (pos["entry_price"] - c0) * contract_size * pos["lots"]
                state["equity"] = state["equity"] + pnl
                ctx.close_position("short")
                state["position"] = None

    # 3. Only one position or pending order at a time
    if state["position"] is not None or state["pending_order"] is not None:
        return

    pip = float(state["pip_size"])
    entry_offset = float(state["entry_offset_pips"]) * pip
    sl_offset = float(state["sl_offset_pips"]) * pip
    risk_amount = float(state["equity"]) * float(state["risk_pct"])
    expiry_bars = int(state["pending_expiry_bars"])

    # LONG setup: SMA20 > SMA80, 2 consecutive bullish candles with HH, HL, HC
    if (
        sma20 > sma80
        and c1 > o1
        and c0 > o0
        and h0 > h1
        and l0 > l1
        and c0 > c1
    ):
        entry_px = round(c0 + entry_offset, 2)
        sl_px = round(l1 - sl_offset, 2)
        sl_dist = entry_px - sl_px
        if sl_dist > 0 and contract_size > 0:
            lots = round(risk_amount / (sl_dist * contract_size), 2)
            if lots >= 0.01:
                ctx.buy(
                    stop_loss=sl_px,
                    take_profit=None,
                    reason="XAUUSD SMA20/80 Long Buy Stop",
                    order_type="stop",
                    order_price=entry_px,
                    expiry_bars=expiry_bars,
                    lots=lots,
                )
                state["pending_order"] = {
                    "direction": "long",
                    "order_price": entry_px,
                    "stop_loss": sl_px,
                    "lots": lots,
                    "risk_amount": risk_amount,
                    "signal_bar": ctx.index,
                    "candles_waited": 0,
                }
        return

    # SHORT setup: SMA20 < SMA80, 2 consecutive bearish candles with LH, LL, LC
    if (
        sma20 < sma80
        and c1 < o1
        and c0 < o0
        and h0 < h1
        and l0 < l1
        and c0 < c1
    ):
        entry_px = round(c0 - entry_offset, 2)
        sl_px = round(h1 + sl_offset, 2)
        sl_dist = sl_px - entry_px
        if sl_dist > 0 and contract_size > 0:
            lots = round(risk_amount / (sl_dist * contract_size), 2)
            if lots >= 0.01:
                ctx.sell(
                    stop_loss=sl_px,
                    take_profit=None,
                    reason="XAUUSD SMA20/80 Short Sell Stop",
                    order_type="stop",
                    order_price=entry_px,
                    expiry_bars=expiry_bars,
                    lots=lots,
                )
                state["pending_order"] = {
                    "direction": "short",
                    "order_price": entry_px,
                    "stop_loss": sl_px,
                    "lots": lots,
                    "risk_amount": risk_amount,
                    "signal_bar": ctx.index,
                    "candles_waited": 0,
                }
'''


def build_xauusd_sma_20_80_spec(
    symbol: str = "XAUUSD",
    timeframe: str = "m30",
    contract_size: float = 100.0,
    risk_pct: float = 1.0,
) -> StrategySpec:
    """Build the StrategySpec for the XAUUSD 30M SMA 20/80 Stop Breakout strategy."""
    return StrategySpec(
        strategy_id="preset_xauusd_sma_20_80",
        name="XAUUSD SMA 20/80 Stop Breakout",
        version=1,
        creation_method="python",
        description=(
            "XAUUSD 30M SMA 20/80 trend-following 2-candle breakout using Buy/Sell Stop orders "
            "(20 pips offset, 10 pips SL offset, 2-candle expiry, 1% equity risk, SMA20 close exit)."
        ),
        symbol=symbol,
        timeframe=timeframe,
        strategy_type="python_callable",
        params={
            "fast_sma": 20,
            "slow_sma": 80,
            "pip_size": 0.01,
            "entry_offset_pips": 20.0,
            "sl_offset_pips": 10.0,
            "pending_expiry_bars": 2,
            "risk_pct": risk_pct / 100.0,
            "contract_size": contract_size,
        },
        order_type="stop",
        order_offset_pips=20.0,
        order_expiry_bars=1,
        risk=RiskConfig(
            risk_mode="percent",
            risk_value=risk_pct,
            max_open_positions=1,
            max_trades_per_day=10,
        ),
        python_code=XAUUSD_SMA_20_80_CODE,
    )
