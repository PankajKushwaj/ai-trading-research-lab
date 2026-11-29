from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from src.core.instrument_specs import InstrumentSpec


@dataclass(frozen=True)
class PositionSizingResult:
    """Shared position sizing breakdown returned by calculator and backtest engines."""

    symbol: str
    lots: float
    raw_lots: float
    risk_amount: float
    actual_risk_amount: float
    risk_pct_of_equity: float
    stop_distance_price: float
    stop_distance_pips: float
    pip_value_per_lot: float
    required_margin: float
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class PnLResult:
    """Exact realized P&L breakdown in account currency."""

    gross_pnl: float
    commission: float
    swap: float
    net_pnl: float
    pips: float
    r_multiple: float | None


def calculate_pip_distance(
    spec: InstrumentSpec,
    price_a: float,
    price_b: float,
) -> float:
    """Return unsigned pip distance between two prices."""
    return spec.price_diff_to_pips(abs(float(price_a) - float(price_b)))


def calculate_monetary_risk(
    account_equity: float,
    risk_mode: str,
    risk_value: float,
) -> float:
    """Resolve monetary risk amount from percent or fixed USD configuration."""
    if account_equity <= 0:
        raise ValueError("Account equity must be positive.")
    mode = risk_mode.strip().lower()
    if mode == "percent":
        if risk_value <= 0 or risk_value > 100:
            raise ValueError("Risk percentage must be in (0, 100].")
        return float(account_equity) * (float(risk_value) / 100.0)
    if mode == "fixed_usd":
        if risk_value <= 0:
            raise ValueError("Fixed USD risk must be positive.")
        return float(risk_value)
    raise ValueError(f"Unsupported monetary risk_mode '{risk_mode}'.")


def calculate_position_size(
    spec: InstrumentSpec,
    account_equity: float,
    entry_price: float,
    stop_loss: float | None,
    risk_mode: str = "percent",
    risk_value: float = 1.0,
    leverage: int | None = None,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> PositionSizingResult:
    """Compute exact lot size and risk metrics using shared instrument specifications."""
    if account_equity <= 0:
        raise ValueError("Account equity must be positive.")
    if entry_price <= 0:
        raise ValueError("Entry price must be positive.")

    mode = risk_mode.strip().lower()
    warnings: list[str] = []
    pip_val = spec.pip_value_per_lot(
        price=entry_price, account_currency=account_currency, fx_rates=fx_rates
    )

    if mode == "fixed_lots":
        if risk_value <= 0:
            raise ValueError("Fixed lot size must be positive.")
        lots = spec.normalize_lots(float(risk_value), clamp_min=False)
        raw_lots = float(risk_value)
        if stop_loss is not None and stop_loss > 0:
            stop_dist = abs(float(entry_price) - float(stop_loss))
            actual_risk = spec.value_per_price_move(
                stop_dist,
                lots=lots,
                price=entry_price,
                account_currency=account_currency,
                fx_rates=fx_rates,
            )
            stop_pips = spec.price_diff_to_pips(stop_dist)
        else:
            stop_dist = 0.0
            stop_pips = 0.0
            actual_risk = 0.0
            warnings.append("No stop loss specified; monetary risk cannot be bounded.")
        margin = spec.required_margin(
            lots=max(lots, spec.min_lot),
            price=entry_price,
            leverage=leverage,
            account_currency=account_currency,
            fx_rates=fx_rates,
        ) if lots > 0 else 0.0
        return PositionSizingResult(
            symbol=spec.symbol,
            lots=lots,
            raw_lots=raw_lots,
            risk_amount=actual_risk,
            actual_risk_amount=actual_risk,
            risk_pct_of_equity=(actual_risk / account_equity) * 100.0,
            stop_distance_price=stop_dist,
            stop_distance_pips=stop_pips,
            pip_value_per_lot=pip_val,
            required_margin=margin,
            warnings=tuple(warnings),
        )

    if stop_loss is None or stop_loss <= 0:
        raise ValueError("Stop loss must be positive for risk-based position sizing.")

    stop_dist = abs(float(entry_price) - float(stop_loss))
    if stop_dist <= 0:
        raise ValueError("Entry price and stop loss cannot be identical.")

    risk_amount = calculate_monetary_risk(account_equity, mode, risk_value)
    loss_per_lot = spec.value_per_price_move(
        price_delta=stop_dist,
        lots=1.0,
        price=entry_price,
        account_currency=account_currency,
        fx_rates=fx_rates,
    )
    if loss_per_lot <= 0:
        raise ValueError("Calculated loss per lot must be positive.")

    raw_lots = risk_amount / loss_per_lot
    lots = spec.normalize_lots(raw_lots, clamp_min=False)
    if lots <= 0:
        warnings.append(
            f"Risk budget (${risk_amount:.2f}) is smaller than minimum lot ({spec.min_lot}) "
            f"risk (${loss_per_lot * spec.min_lot:.2f}); position skipped (0.0 lots)."
        )
    actual_risk = loss_per_lot * lots
    margin = (
        spec.required_margin(
            lots=lots,
            price=entry_price,
            leverage=leverage,
            account_currency=account_currency,
            fx_rates=fx_rates,
        )
        if lots > 0
        else 0.0
    )
    if margin > account_equity:
        warnings.append(
            f"Required margin (${margin:,.2f}) exceeds account equity (${account_equity:,.2f})."
        )

    return PositionSizingResult(
        symbol=spec.symbol,
        lots=lots,
        raw_lots=raw_lots,
        risk_amount=risk_amount,
        actual_risk_amount=actual_risk,
        risk_pct_of_equity=(actual_risk / account_equity) * 100.0,
        stop_distance_price=stop_dist,
        stop_distance_pips=spec.price_diff_to_pips(stop_dist),
        pip_value_per_lot=pip_val,
        required_margin=margin,
        warnings=tuple(warnings),
    )


def calculate_pnl(
    spec: InstrumentSpec,
    direction: str,
    entry_price: float,
    exit_price: float,
    lots: float,
    commission: float = 0.0,
    swap: float = 0.0,
    initial_risk: float | None = None,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> PnLResult:
    """Calculate exact spot P&L, pip delta, and R-multiple in account_currency.

    Uses exit_price for quote->account conversion on pairs like USDJPY/USDCHF/USDCAD,
    matching spot FX settlement.
    """
    side = direction.strip().lower()
    if side not in ("long", "short", "buy", "sell"):
        raise ValueError(f"Invalid trade direction '{direction}'.")
    if lots <= 0:
        raise ValueError("Lots must be positive.")

    sign = 1.0 if side in ("long", "buy") else -1.0
    price_delta = (float(exit_price) - float(entry_price)) * sign
    gross = spec.value_per_price_move(
        price_delta=price_delta,
        lots=float(lots),
        price=float(exit_price),
        account_currency=account_currency,
        fx_rates=fx_rates,
    )
    net = gross - float(commission) + float(swap)
    pips = spec.price_diff_to_pips(price_delta)
    r_mult = (net / float(initial_risk)) if (initial_risk and initial_risk > 0) else None
    return PnLResult(
        gross_pnl=gross,
        commission=float(commission),
        swap=float(swap),
        net_pnl=net,
        pips=pips,
        r_multiple=r_mult,
    )


def calculate_spread_cost(
    spec: InstrumentSpec,
    spread_pips: float,
    lots: float,
    price: float | None = None,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> float:
    """Monetary spread cost for a given spread in pips and lot size."""
    if spread_pips < 0 or lots < 0:
        raise ValueError("Spread and lots cannot be negative.")
    return spec.value_per_price_move(
        price_delta=spec.pips_to_price_diff(spread_pips),
        lots=lots,
        price=price,
        account_currency=account_currency,
        fx_rates=fx_rates,
    )


def calculate_commission(
    commission_per_lot_round_turn: float,
    lots: float,
) -> float:
    """Round-turn commission cost in account currency."""
    if commission_per_lot_round_turn < 0 or lots < 0:
        raise ValueError("Commission and lots cannot be negative.")
    return float(commission_per_lot_round_turn) * float(lots)
