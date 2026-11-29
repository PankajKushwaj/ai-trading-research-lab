from __future__ import annotations

from datetime import datetime
from typing import Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from src.core.calculator_engine import calculate_commission, calculate_spread_cost
from src.core.calculators import CalcResult
from src.core.instrument_specs import InstrumentSpec


def forex_pip_calc(
    spec: InstrumentSpec,
    price_a: float,
    price_b: float,
    lots: float = 1.0,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """1. Forex Pip Calculator."""
    pips = spec.price_diff_to_pips(abs(price_a - price_b))
    val = spec.value_per_price_move(abs(price_a - price_b), lots=lots, price=price_b, account_currency=account_currency, fx_rates=fx_rates)
    return CalcResult(
        name="Forex Pip Calculator",
        primary_value=round(pips, 2),
        unit="pips",
        formula="Pips = |A - B| / Pip Size; Value = Pips × Pip Value/Lot × Lots",
        steps=(
            f"{spec.symbol} pip size = {spec.pip_size} -> {pips:.2f} pips",
            f"Monetary value for {lots:.2f} lots = {val:,.2f} {account_currency}",
        ),
        details={"pips": round(pips, 2), "monetary_value": round(val, 2)},
    )


def xauusd_point_tick_calc(
    xau_spec: InstrumentSpec,
    price_move: float,
    lots: float = 1.0,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """2. XAUUSD Point and Tick Calculator."""
    pips = price_move / xau_spec.pip_size
    points = price_move / xau_spec.point_size
    ticks = price_move / xau_spec.tick_size
    val = xau_spec.value_per_price_move(price_move, lots=lots, account_currency=account_currency, fx_rates=fx_rates)
    return CalcResult(
        name="XAUUSD Point & Tick",
        primary_value=round(val, 2),
        unit=account_currency,
        formula="Value = Price Move × Contract Size (oz/lot) × Lots",
        steps=(
            f"Contract size = {xau_spec.contract_size:,.0f} {xau_spec.contract_unit}/lot, Lots = {lots:.2f}",
            f"Price move ${price_move:.3f} = {pips:.2f} pips = {points:.1f} points = {ticks:.1f} ticks",
            f"Value = {val:,.2f} {account_currency}",
        ),
        details={"pips": round(pips, 2), "points": round(points, 1), "ticks": round(ticks, 1), "value": round(val, 2)},
    )


def spread_cost_calc(
    spec: InstrumentSpec,
    spread_pips: float,
    lots: float,
    price: float | None = None,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """3. Spread Cost Calculator."""
    cost = calculate_spread_cost(spec, spread_pips, lots, price=price, account_currency=account_currency, fx_rates=fx_rates)
    return CalcResult(
        name="Spread Cost",
        primary_value=round(cost, 2),
        unit=account_currency,
        formula="Spread Cost = Spread Pips × Pip Value per Lot × Lots",
        steps=(
            f"Spread = {spread_pips:.2f} pips on {lots:.2f} lots of {spec.symbol}",
            f"Spread Cost = {cost:,.2f} {account_currency}",
        ),
        details={"spread_cost": round(cost, 2)},
    )


def commission_calc(commission_per_lot_rt: float, lots: float, account_currency: str = "USD") -> CalcResult:
    """4. Commission Calculator."""
    comm = calculate_commission(commission_per_lot_rt, lots)
    return CalcResult(
        name="Commission",
        primary_value=round(comm, 2),
        unit=account_currency,
        formula="Commission = Round-Turn Rate per Lot × Lots",
        steps=(f"${commission_per_lot_rt:.2f}/lot × {lots:.2f} lots = {comm:,.2f} {account_currency} (half-turn = {comm/2:,.2f})",),
        details={"round_turn": round(comm, 2), "per_side": round(comm / 2.0, 2)},
    )


def swap_calc(
    spec: InstrumentSpec,
    lots: float,
    swap_points_per_night: float,
    nights: int,
    triple_swap_wednesday: bool = True,
    price: float | None = None,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """5. Swap Calculator (using points per night and optional triple-swap multiplier)."""
    if lots <= 0 or nights < 0:
        raise ValueError("Lots must be positive and nights non-negative.")
    eff_nights = nights + (2 * (nights // 7)) if triple_swap_wednesday and nights >= 7 else nights
    pt_val = spec.point_value_per_lot(price=price, account_currency=account_currency, fx_rates=fx_rates)
    total_swap = swap_points_per_night * pt_val * lots * eff_nights
    return CalcResult(
        name="Swap Financing",
        primary_value=round(total_swap, 2),
        unit=account_currency,
        formula="Swap = Swap Points × Point Value/Lot × Lots × Effective Nights",
        steps=(
            f"Point value = {pt_val:,.4f} {account_currency}/pt, Effective nights = {eff_nights}",
            f"Swap = {swap_points_per_night:+.2f} pts × {pt_val:,.4f} × {lots:.2f} × {eff_nights} = {total_swap:+,.2f} {account_currency}",
        ),
        details={"effective_nights": eff_nights, "total_swap": round(total_swap, 2)},
    )


def margin_calc(
    spec: InstrumentSpec,
    lots: float,
    price: float,
    leverage: int,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """6. Margin Calculator."""
    margin = spec.required_margin(lots=lots, price=price, leverage=leverage, account_currency=account_currency, fx_rates=fx_rates)
    notional = margin * leverage
    return CalcResult(
        name="Required Margin",
        primary_value=round(margin, 2),
        unit=account_currency,
        formula="Margin = (Lots × Contract Size × Price × Conv Rate) / Leverage",
        steps=(
            f"Notional exposure = {notional:,.2f} {account_currency}",
            f"Margin at 1:{leverage} leverage = {notional:,.2f} / {leverage} = {margin:,.2f} {account_currency}",
        ),
        details={"margin": round(margin, 2), "notional": round(notional, 2)},
    )


def leverage_calc(account_equity: float, total_notional_value: float) -> CalcResult:
    """7. Effective Leverage Calculator."""
    if account_equity <= 0 or total_notional_value < 0:
        raise ValueError("Equity must be positive and notional non-negative.")
    eff_lev = total_notional_value / account_equity
    warnings = ("Effective leverage above 30:1 carries elevated liquidation risk.",) if eff_lev > 30 else ()
    return CalcResult(
        name="Effective Leverage",
        primary_value=round(eff_lev, 2),
        unit=":1",
        formula="Effective Leverage = Total Position Notional / Account Equity",
        steps=(f"{total_notional_value:,.2f} / {account_equity:,.2f} = {eff_lev:.2f}:1",),
        details={"effective_leverage": round(eff_lev, 2)},
        warnings=warnings,
    )


def currency_conversion_calc(
    amount: float,
    from_currency: str,
    to_currency: str,
    fx_rates: Mapping[str, float],
) -> CalcResult:
    """8. Currency Conversion Calculator via direct, inverse, or USD bridge."""
    src = from_currency.strip().upper()
    dst = to_currency.strip().upper()
    if src == dst:
        return CalcResult(
            name="Currency Conversion",
            primary_value=round(amount, 4),
            unit=dst,
            formula="Same currency (rate = 1.0)",
            steps=(f"{amount:,.4f} {src} = {amount:,.4f} {dst}",),
            details={"rate": 1.0},
        )

    def _to_usd(ccy: str) -> float:
        if ccy == "USD":
            return 1.0
        if f"{ccy}USD" in fx_rates and fx_rates[f"{ccy}USD"] > 0:
            return float(fx_rates[f"{ccy}USD"])
        if f"USD{ccy}" in fx_rates and fx_rates[f"USD{ccy}"] > 0:
            return 1.0 / float(fx_rates[f"USD{ccy}"])
        raise ValueError(f"Missing FX rate for {ccy}/USD.")

    if f"{src}{dst}" in fx_rates and fx_rates[f"{src}{dst}"] > 0:
        rate = float(fx_rates[f"{src}{dst}"])
    elif f"{dst}{src}" in fx_rates and fx_rates[f"{dst}{src}"] > 0:
        rate = 1.0 / float(fx_rates[f"{dst}{src}"])
    else:
        rate = _to_usd(src) / _to_usd(dst)

    converted = amount * rate
    return CalcResult(
        name="Currency Conversion",
        primary_value=round(converted, 4),
        unit=dst,
        formula=f"Converted = Amount ({src}) × Rate ({src}->{dst})",
        steps=(f"Effective rate {src}/{dst} = {rate:.6f}", f"{amount:,.4f} {src} × {rate:.6f} = {converted:,.4f} {dst}"),
        details={"rate": round(rate, 6), "converted": round(converted, 4)},
    )


def atr_stop_loss_calc(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    atr_value: float,
    atr_multiplier: float = 1.5,
) -> CalcResult:
    """9. ATR-based Stop Loss Calculator."""
    if atr_value <= 0 or atr_multiplier <= 0:
        raise ValueError("ATR and multiplier must be positive.")
    dist = atr_value * atr_multiplier
    is_long = direction.strip().lower() in ("long", "buy")
    sl = spec.round_price(entry_price - dist if is_long else entry_price + dist)
    pips = spec.price_diff_to_pips(dist)
    return CalcResult(
        name="ATR Stop Loss",
        primary_value=sl,
        unit="price",
        formula="SL = Entry ∓ (ATR × Multiplier)",
        steps=(
            f"ATR stop distance = {atr_value:.{spec.price_decimals}f} × {atr_multiplier} = {dist:.{spec.price_decimals}f} ({pips:.1f} pips)",
            f"ATR SL Price = {sl:.{spec.price_decimals}f}",
        ),
        details={"sl_price": sl, "sl_pips": round(pips, 2), "distance_price": dist},
    )


def volatility_calc(
    spec: InstrumentSpec,
    closes: Sequence[float],
    periods_per_year: int = 252,
) -> CalcResult:
    """10. Volatility Calculator from historical closes."""
    arr = np.asarray(closes, dtype=float)
    if len(arr) < 3 or np.any(arr <= 0):
        raise ValueError("Provide at least 3 positive prices.")
    rets = np.diff(np.log(arr))
    period_vol_pct = float(np.std(rets, ddof=1) * 100.0)
    ann_vol_pct = float(period_vol_pct * np.sqrt(periods_per_year))
    range_pips = spec.price_diff_to_pips(float(np.max(arr) - np.min(arr)))
    return CalcResult(
        name="Historical Volatility",
        primary_value=round(ann_vol_pct, 2),
        unit="% ann.",
        formula="σ_ann = std(ln(P_t / P_{t-1})) × √N_periods",
        steps=(
            f"Sample bars = {len(arr)}, Period log-return σ = {period_vol_pct:.4f}%",
            f"Annualized ({periods_per_year} periods/yr) = {ann_vol_pct:.2f}% | Range = {range_pips:.1f} pips",
        ),
        details={"period_vol_pct": round(period_vol_pct, 4), "annualized_vol_pct": round(ann_vol_pct, 2), "range_pips": round(range_pips, 1)},
    )


def session_time_converter_calc(
    dt_iso: str,
    source_tz: str = "UTC",
) -> CalcResult:
    """11. Forex Session Time Converter (DST-aware across major hubs)."""
    raw = datetime.fromisoformat(dt_iso.strip().replace("Z", "+00:00"))
    if raw.tzinfo is None:
        raw = raw.replace(tzinfo=ZoneInfo(source_tz))
    zones = {
        "UTC": "UTC",
        "New York": "America/New_York",
        "London": "Europe/London",
        "Tokyo": "Asia/Tokyo",
        "Sydney": "Australia/Sydney",
        "India (IST)": "Asia/Kolkata",
    }
    converted = {label: raw.astimezone(ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M %Z") for label, tz in zones.items()}
    return CalcResult(
        name="Forex Session Time Converter",
        primary_value=converted["New York"],
        unit="NY Time",
        formula="DST-aware ZoneInfo conversion from source timestamp",
        steps=tuple(f"{k}: {v}" for k, v in converted.items()),
        details=converted,
    )


def trading_cost_calc(
    spec: InstrumentSpec,
    lots: float,
    spread_pips: float,
    commission_per_lot_rt: float,
    slippage_pips: float = 0.0,
    swap_usd: float = 0.0,
    price: float | None = None,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """12. Total All-In Trading Cost Calculator."""
    spread_c = calculate_spread_cost(spec, spread_pips, lots, price=price, account_currency=account_currency, fx_rates=fx_rates)
    comm_c = calculate_commission(commission_per_lot_rt, lots)
    slip_c = calculate_spread_cost(spec, slippage_pips, lots, price=price, account_currency=account_currency, fx_rates=fx_rates)
    total = spread_c + comm_c + slip_c - swap_usd
    return CalcResult(
        name="Total Trading Cost",
        primary_value=round(total, 2),
        unit=account_currency,
        formula="Total Cost = Spread Cost + Commission + Slippage - Swap",
        steps=(
            f"Spread ({spread_pips}p) = {spread_c:,.2f} | Commission = {comm_c:,.2f} | Slippage ({slippage_pips}p) = {slip_c:,.2f} | Swap = {swap_usd:+,.2f}",
            f"All-in Cost = {total:,.2f} {account_currency}",
        ),
        details={
            "spread_cost": round(spread_c, 2),
            "commission": round(comm_c, 2),
            "slippage_cost": round(slip_c, 2),
            "net_swap": round(swap_usd, 2),
            "total_cost": round(total, 2),
        },
    )
