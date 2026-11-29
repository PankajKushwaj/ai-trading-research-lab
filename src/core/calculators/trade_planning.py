from __future__ import annotations

from typing import Mapping, Sequence

from src.core.calculator_engine import (
    calculate_commission,
    calculate_pnl,
    calculate_position_size,
    calculate_spread_cost,
)
from src.core.calculators import CalcResult
from src.core.instrument_specs import InstrumentSpec


def risk_to_reward_calc(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
) -> CalcResult:
    """1. Risk-to-Reward Calculator."""
    side = direction.strip().lower()
    if side not in ("long", "short", "buy", "sell"):
        raise ValueError("Direction must be 'long' or 'short'.")
    is_long = side in ("long", "buy")
    risk_dist = (entry_price - stop_loss) if is_long else (stop_loss - entry_price)
    reward_dist = (take_profit - entry_price) if is_long else (entry_price - take_profit)
    if risk_dist <= 0:
        raise ValueError("Stop loss must be on the protective side of entry price.")
    if reward_dist <= 0:
        raise ValueError("Take profit must be on the profitable side of entry price.")

    risk_pips = spec.price_diff_to_pips(risk_dist)
    reward_pips = spec.price_diff_to_pips(reward_dist)
    rr = reward_dist / risk_dist
    req_wr = (1.0 / (1.0 + rr)) * 100.0
    warnings = ("R:R below 1:1 requires >50% win rate to break even.",) if rr < 1.0 else ()

    return CalcResult(
        name="Risk-to-Reward",
        primary_value=round(rr, 3),
        unit="R",
        formula="RR = |Take Profit - Entry| / |Entry - Stop Loss|",
        steps=(
            f"Risk distance = {risk_dist:.{spec.price_decimals}f} ({risk_pips:.1f} pips)",
            f"Reward distance = {reward_dist:.{spec.price_decimals}f} ({reward_pips:.1f} pips)",
            f"RR = {reward_pips:.1f} / {risk_pips:.1f} = 1 : {rr:.2f}",
            f"Break-even win rate = 1 / (1 + {rr:.2f}) = {req_wr:.2f}%",
        ),
        details={
            "risk_pips": round(risk_pips, 2),
            "reward_pips": round(reward_pips, 2),
            "required_win_rate_pct": round(req_wr, 2),
        },
        warnings=warnings,
    )


def position_size_calc(
    spec: InstrumentSpec,
    account_equity: float,
    entry_price: float,
    stop_loss: float,
    risk_mode: str = "percent",
    risk_value: float = 1.0,
    leverage: int | None = None,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """2. Position Size Calculator & 3. Lot Size Calculator."""
    res = calculate_position_size(
        spec=spec,
        account_equity=account_equity,
        entry_price=entry_price,
        stop_loss=stop_loss,
        risk_mode=risk_mode,
        risk_value=risk_value,
        leverage=leverage,
        account_currency=account_currency,
        fx_rates=fx_rates,
    )
    units = res.lots * spec.contract_size
    return CalcResult(
        name="Position & Lot Size",
        primary_value=round(res.lots, 2),
        unit="lots",
        formula="Lots = Risk Amount / (Stop Pips × Pip Value per Lot)",
        steps=(
            f"Account equity = {account_equity:,.2f} {account_currency}, target risk = {res.risk_amount:,.2f} {account_currency}",
            f"Stop distance = {res.stop_distance_price:.{spec.price_decimals}f} ({res.stop_distance_pips:.1f} pips)",
            f"Pip value per 1.00 lot ({spec.contract_size:,.0f} {spec.contract_unit}) = {res.pip_value_per_lot:,.4f} {account_currency}",
            f"Raw lots = {res.raw_lots:.4f} -> Normalized ({spec.lot_step} step) = {res.lots:.2f} lots ({units:,.0f} {spec.contract_unit})",
        ),
        details={
            "lots": res.lots,
            "raw_lots": round(res.raw_lots, 4),
            "units": round(units, 2),
            "actual_risk": round(res.actual_risk_amount, 2),
            "risk_pct": round(res.risk_pct_of_equity, 3),
            "stop_pips": round(res.stop_distance_pips, 2),
            "pip_value_per_lot": round(res.pip_value_per_lot, 4),
            "required_margin": round(res.required_margin, 2),
        },
        warnings=res.warnings,
    )


def pip_value_calc(
    spec: InstrumentSpec,
    lots: float = 1.0,
    price: float | None = None,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """4. Pip Value Calculator."""
    if lots <= 0:
        raise ValueError("Lots must be positive.")
    per_lot = spec.pip_value_per_lot(price=price, account_currency=account_currency, fx_rates=fx_rates)
    for_lots = per_lot * lots
    return CalcResult(
        name="Pip Value",
        primary_value=round(for_lots, 4),
        unit=f"{account_currency}/pip",
        formula="Pip Value = Pip Size × Contract Size × Lots × (Quote→Account FX Rate)",
        steps=(
            f"Instrument = {spec.symbol}, Pip Size = {spec.pip_size}, Contract = {spec.contract_size:,.0f} {spec.contract_unit}",
            f"1.00 lot pip value = {per_lot:,.4f} {account_currency}",
            f"For {lots:.2f} lots = {per_lot:,.4f} × {lots:.2f} = {for_lots:,.4f} {account_currency}/pip",
        ),
        details={"per_lot": round(per_lot, 4), "for_lots": round(for_lots, 4)},
    )


def pip_distance_calc(spec: InstrumentSpec, price_a: float, price_b: float) -> CalcResult:
    """5. Pip Distance Calculator."""
    if price_a <= 0 or price_b <= 0:
        raise ValueError("Prices must be positive.")
    diff = abs(float(price_a) - float(price_b))
    pips = spec.price_diff_to_pips(diff)
    points = diff / spec.point_size
    ticks = diff / spec.tick_size
    return CalcResult(
        name="Pip Distance",
        primary_value=round(pips, 2),
        unit="pips",
        formula="Pips = |Price A - Price B| / Pip Size",
        steps=(
            f"Price delta = |{price_a:.{spec.price_decimals}f} - {price_b:.{spec.price_decimals}f}| = {diff:.{spec.price_decimals}f}",
            f"Pips (pip={spec.pip_size}) = {pips:.2f} | Points ({spec.point_size}) = {points:.1f} | Ticks ({spec.tick_size}) = {ticks:.1f}",
        ),
        details={"price_delta": diff, "pips": round(pips, 2), "points": round(points, 1), "ticks": round(ticks, 1)},
    )


def profit_loss_calc(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    exit_price: float,
    lots: float,
    commission: float = 0.0,
    swap: float = 0.0,
    spread_pips: float = 0.0,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """6. Profit and Loss Calculator."""
    pnl = calculate_pnl(
        spec=spec,
        direction=direction,
        entry_price=entry_price,
        exit_price=exit_price,
        lots=lots,
        commission=commission,
        swap=swap,
        account_currency=account_currency,
        fx_rates=fx_rates,
    )
    spread_cost = calculate_spread_cost(
        spec, spread_pips, lots, price=entry_price, account_currency=account_currency, fx_rates=fx_rates
    )
    return CalcResult(
        name="Profit & Loss",
        primary_value=round(pnl.net_pnl, 2),
        unit=account_currency,
        formula="Net PnL = (Exit - Entry) × Sign × Contract Size × Lots × Conv - Commission + Swap",
        steps=(
            f"Direction = {direction.upper()}, Lots = {lots:.2f}, Pip Move = {pnl.pips:+.2f} pips",
            f"Gross PnL = {pnl.gross_pnl:+,.2f} {account_currency}",
            f"Commission = -{commission:,.2f}, Swap = {swap:+,.2f} (Est. spread cost = {spread_cost:,.2f})",
            f"Net PnL = {pnl.net_pnl:+,.2f} {account_currency}",
        ),
        details={
            "gross_pnl": round(pnl.gross_pnl, 2),
            "net_pnl": round(pnl.net_pnl, 2),
            "pips": round(pnl.pips, 2),
            "est_spread_cost": round(spread_cost, 2),
        },
    )


def stop_loss_calc(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    lots: float,
    risk_amount: float,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """7. Stop Loss Calculator (solves exact SL price from monetary risk & lots)."""
    if entry_price <= 0 or lots <= 0 or risk_amount <= 0:
        raise ValueError("Entry price, lots, and risk amount must be positive.")
    pip_val_total = spec.pip_value_per_lot(
        price=entry_price, account_currency=account_currency, fx_rates=fx_rates
    ) * lots
    sl_pips = risk_amount / pip_val_total
    delta = spec.pips_to_price_diff(sl_pips)
    is_long = direction.strip().lower() in ("long", "buy")
    sl_px = spec.round_price(entry_price - delta if is_long else entry_price + delta)
    warnings = ("Calculated stop loss is <= 0; reduce risk or increase lot size.",) if sl_px <= 0 else ()
    return CalcResult(
        name="Stop Loss Price",
        primary_value=sl_px,
        unit="price",
        formula="SL Pips = Risk Amount / (Lots × Pip Value per Lot); SL = Entry ± SL Pips",
        steps=(
            f"Pip value for {lots:.2f} lots = {pip_val_total:,.4f} {account_currency}/pip",
            f"Allowable SL distance = {risk_amount:,.2f} / {pip_val_total:,.4f} = {sl_pips:.2f} pips ({delta:.{spec.price_decimals}f})",
            f"Stop Loss Price ({'LONG' if is_long else 'SHORT'}) = {sl_px:.{spec.price_decimals}f}",
        ),
        details={"sl_price": sl_px, "sl_pips": round(sl_pips, 2)},
        warnings=warnings,
    )


def take_profit_calc(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    lots: float,
    target_profit: float,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """8. Take Profit Calculator (solves exact TP price from monetary target & lots)."""
    if entry_price <= 0 or lots <= 0 or target_profit <= 0:
        raise ValueError("Entry price, lots, and target profit must be positive.")
    pip_val_total = spec.pip_value_per_lot(
        price=entry_price, account_currency=account_currency, fx_rates=fx_rates
    ) * lots
    tp_pips = target_profit / pip_val_total
    delta = spec.pips_to_price_diff(tp_pips)
    is_long = direction.strip().lower() in ("long", "buy")
    tp_px = spec.round_price(entry_price + delta if is_long else entry_price - delta)
    return CalcResult(
        name="Take Profit Price",
        primary_value=tp_px,
        unit="price",
        formula="TP Pips = Target Profit / (Lots × Pip Value per Lot); TP = Entry ± TP Pips",
        steps=(
            f"Pip value for {lots:.2f} lots = {pip_val_total:,.4f} {account_currency}/pip",
            f"Required TP distance = {target_profit:,.2f} / {pip_val_total:,.4f} = {tp_pips:.2f} pips ({delta:.{spec.price_decimals}f})",
            f"Take Profit Price ({'LONG' if is_long else 'SHORT'}) = {tp_px:.{spec.price_decimals}f}",
        ),
        details={"tp_price": tp_px, "tp_pips": round(tp_pips, 2)},
    )


def breakeven_calc(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    lots: float,
    commission_per_lot: float = 0.0,
    spread_pips: float = 0.0,
    extra_buffer_pips: float = 0.0,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """9. Break-even Calculator (price covering commission, spread & optional buffer)."""
    if entry_price <= 0 or lots <= 0:
        raise ValueError("Entry price and lots must be positive.")
    comm_total = calculate_commission(commission_per_lot, lots)
    pip_val_total = spec.pip_value_per_lot(
        price=entry_price, account_currency=account_currency, fx_rates=fx_rates
    ) * lots
    comm_pips = comm_total / pip_val_total if pip_val_total > 0 else 0.0
    total_pips = comm_pips + float(spread_pips) + float(extra_buffer_pips)
    delta = spec.pips_to_price_diff(total_pips)
    is_long = direction.strip().lower() in ("long", "buy")
    be_px = spec.round_price(entry_price + delta if is_long else entry_price - delta)
    return CalcResult(
        name="True Break-Even Price",
        primary_value=be_px,
        unit="price",
        formula="BE Offset Pips = (Commission / (Lots × Pip Value)) + Spread Pips + Buffer Pips",
        steps=(
            f"Total commission = {comm_total:,.2f} {account_currency} = {comm_pips:.2f} pips",
            f"Total BE offset = {comm_pips:.2f} + {spread_pips:.2f} + {extra_buffer_pips:.2f} = {total_pips:.2f} pips",
            f"True Break-Even Price = {be_px:.{spec.price_decimals}f}",
        ),
        details={"breakeven_price": be_px, "offset_pips": round(total_pips, 2), "commission_pips": round(comm_pips, 2)},
    )


def trailing_stop_calc(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    current_favorable_price: float,
    trailing_distance_pips: float,
    current_stop_loss: float,
) -> CalcResult:
    """10. Trailing Stop Calculator."""
    if trailing_distance_pips <= 0:
        raise ValueError("Trailing distance must be positive.")
    delta = spec.pips_to_price_diff(trailing_distance_pips)
    is_long = direction.strip().lower() in ("long", "buy")
    candidate = spec.round_price(
        (current_favorable_price - delta) if is_long else (current_favorable_price + delta)
    )
    updated_sl = max(current_stop_loss, candidate) if is_long else min(current_stop_loss, candidate)
    locked_pips = spec.price_diff_to_pips((updated_sl - entry_price) if is_long else (entry_price - updated_sl))
    return CalcResult(
        name="Trailing Stop",
        primary_value=updated_sl,
        unit="price",
        formula="New SL = max/min(Current SL, Best Price ∓ Trailing Distance)",
        steps=(
            f"Candidate SL = {current_favorable_price:.{spec.price_decimals}f} {'-' if is_long else '+'} {delta:.{spec.price_decimals}f} = {candidate:.{spec.price_decimals}f}",
            f"Ratcheted SL = {updated_sl:.{spec.price_decimals}f} (Locked pips vs entry: {locked_pips:+.1f})",
        ),
        details={"updated_sl": updated_sl, "candidate_sl": candidate, "locked_pips": round(locked_pips, 2)},
    )


def partial_profit_calc(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    stop_loss: float,
    total_lots: float,
    partial_close_pct: float,
    partial_exit_price: float,
    runner_exit_price: float,
    commission_per_lot: float = 0.0,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """11. Partial Profit Calculator."""
    if not (0.0 < partial_close_pct < 100.0):
        raise ValueError("Partial close percentage must be between 0 and 100.")
    close_lots = spec.normalize_lots(total_lots * (partial_close_pct / 100.0))
    rem_lots = round(total_lots - close_lots, 8)
    if close_lots <= 0 or rem_lots <= 0:
        raise ValueError("Lot size is too small to split at configured lot_step.")

    p1 = calculate_pnl(spec, direction, entry_price, partial_exit_price, close_lots, account_currency=account_currency, fx_rates=fx_rates)
    p2 = calculate_pnl(spec, direction, entry_price, runner_exit_price, rem_lots, account_currency=account_currency, fx_rates=fx_rates)
    comm = calculate_commission(commission_per_lot, total_lots)
    total_net = p1.gross_pnl + p2.gross_pnl - comm
    init_risk = spec.value_per_price_move(abs(entry_price - stop_loss), lots=total_lots, price=entry_price, account_currency=account_currency, fx_rates=fx_rates)
    blended_r = total_net / init_risk if init_risk > 0 else 0.0
    return CalcResult(
        name="Partial Profit Breakdown",
        primary_value=round(total_net, 2),
        unit=account_currency,
        formula="Net = Partial Gross + Runner Gross - Total Commission",
        steps=(
            f"Part 1 ({close_lots:.2f} lots @ {partial_exit_price:.{spec.price_decimals}f}): {p1.gross_pnl:+,.2f} {account_currency}",
            f"Runner ({rem_lots:.2f} lots @ {runner_exit_price:.{spec.price_decimals}f}): {p2.gross_pnl:+,.2f} {account_currency}",
            f"Total Commission = -{comm:,.2f} -> Blended Net = {total_net:+,.2f} {account_currency} ({blended_r:+.2f}R)",
        ),
        details={
            "partial_lots": close_lots,
            "runner_lots": rem_lots,
            "partial_gross": round(p1.gross_pnl, 2),
            "runner_gross": round(p2.gross_pnl, 2),
            "total_net": round(total_net, 2),
            "blended_r": round(blended_r, 3),
        },
    )


def average_entry_price_calc(
    spec: InstrumentSpec,
    entries: Sequence[tuple[float, float]],
) -> CalcResult:
    """12. Average Entry Price Calculator for scaled-in legs [(price, lots), ...]."""
    if not entries:
        raise ValueError("Provide at least one (price, lots) entry.")
    total_lots = sum(float(l) for _, l in entries)
    if total_lots <= 0 or any(p <= 0 or l <= 0 for p, l in entries):
        raise ValueError("All entry prices and lot sizes must be positive.")
    weighted_sum = sum(float(p) * float(l) for p, l in entries)
    avg_px = spec.round_price(weighted_sum / total_lots)
    return CalcResult(
        name="Average Entry Price",
        primary_value=avg_px,
        unit="price",
        formula="Avg Price = Σ(Price_i × Lots_i) / Σ(Lots_i)",
        steps=(
            f"Entries count = {len(entries)}, Total lots = {total_lots:.2f}",
            f"Weighted sum = {weighted_sum:,.4f} / {total_lots:.2f} = {avg_px:.{spec.price_decimals}f}",
        ),
        details={"average_price": avg_px, "total_lots": round(total_lots, 4)},
    )
