from __future__ import annotations

import math
from typing import Mapping, Sequence

from src.core.calculators import CalcResult
from src.core.instrument_specs import InstrumentSpec


def daily_drawdown_calc(
    day_start_balance: float,
    day_start_equity: float,
    daily_dd_limit_pct: float,
    current_equity: float,
    basis: str = "higher_of_balance_or_equity",
) -> CalcResult:
    """1. Prop Firm Daily Drawdown Calculator."""
    if daily_dd_limit_pct <= 0 or day_start_balance <= 0:
        raise ValueError("Daily DD limit and day start balance must be positive.")
    b = basis.strip().lower()
    if b == "balance":
        ref = day_start_balance
    elif b == "equity":
        ref = day_start_equity
    else:
        ref = max(day_start_balance, day_start_equity)

    max_loss = ref * (daily_dd_limit_pct / 100.0)
    breach_level = ref - max_loss
    remaining = current_equity - breach_level
    used_pct = ((ref - current_equity) / max_loss) * 100.0 if max_loss > 0 else 0.0
    warnings = ("Daily drawdown breached!",) if remaining <= 0 else ()
    return CalcResult(
        name="Prop Daily Drawdown",
        primary_value=round(remaining, 2),
        unit="USD remaining",
        formula="Daily Breach = Ref - Ref × (Daily DD% / 100)",
        steps=(
            f"Reference ({basis}) = ${ref:,.2f}, Daily Limit = ${max_loss:,.2f}",
            f"Breach Level = ${breach_level:,.2f} | Current Equity = ${current_equity:,.2f} -> Remaining = ${remaining:,.2f}",
        ),
        details={"reference": round(ref, 2), "breach_level": round(breach_level, 2), "remaining_usd": round(remaining, 2), "used_pct": round(used_pct, 2)},
        warnings=warnings,
    )


def overall_drawdown_calc(
    initial_balance: float,
    overall_dd_pct: float,
    current_equity: float,
    peak_equity: float | None = None,
    trailing: bool = False,
    lock_at_initial: bool = True,
) -> CalcResult:
    """2. Overall, 3. Static, and 4. Trailing Drawdown Calculator."""
    if initial_balance <= 0 or overall_dd_pct <= 0:
        raise ValueError("Initial balance and overall DD % must be positive.")
    max_dd_amt = initial_balance * (overall_dd_pct / 100.0)
    if trailing:
        hwm = max(initial_balance, float(peak_equity or initial_balance), current_equity)
        raw_floor = hwm - max_dd_amt
        floor = min(raw_floor, initial_balance) if lock_at_initial else raw_floor
        mode = "Trailing"
    else:
        hwm = initial_balance
        floor = initial_balance - max_dd_amt
        mode = "Static"
    remaining = current_equity - floor
    warnings = (f"{mode} overall drawdown breached!",) if remaining <= 0 else ()
    return CalcResult(
        name=f"Prop {mode} Overall Drawdown",
        primary_value=round(remaining, 2),
        unit="USD remaining",
        formula=f"{mode} Breach = {'HWM' if trailing else 'Initial'} - Initial × (Overall DD% / 100)",
        steps=(
            f"Reference = ${hwm:,.2f}, Allowed DD = ${max_dd_amt:,.2f}",
            f"{mode} Breach Floor = ${floor:,.2f} | Current Equity = ${current_equity:,.2f} -> Remaining = ${remaining:,.2f}",
        ),
        details={"mode": mode, "floor_equity": round(floor, 2), "remaining_usd": round(remaining, 2), "high_water_mark": round(hwm, 2)},
        warnings=warnings,
    )


def remaining_loss_allowance_calc(
    daily_remaining_usd: float,
    overall_remaining_usd: float,
) -> CalcResult:
    """5. Remaining Loss Allowance (binding minimum of daily vs overall buffer)."""
    binding = min(daily_remaining_usd, overall_remaining_usd)
    driver = "Daily Drawdown" if daily_remaining_usd <= overall_remaining_usd else "Overall Drawdown"
    return CalcResult(
        name="Remaining Loss Allowance",
        primary_value=round(binding, 2),
        unit="USD",
        formula="Binding Allowance = min(Daily Remaining, Overall Remaining)",
        steps=(f"min(${daily_remaining_usd:,.2f}, ${overall_remaining_usd:,.2f}) = ${binding:,.2f} (governed by {driver})",),
        details={"binding_allowance": round(binding, 2), "governing_rule": driver},
    )


def profit_target_and_progress_calc(
    initial_balance: float,
    profit_target_pct: float,
    current_balance: float,
    remaining_trading_days: int = 10,
) -> CalcResult:
    """6. Profit Target, 7. Required Daily Profit, and 9. Challenge Progress Calculator."""
    if initial_balance <= 0 or profit_target_pct <= 0 or remaining_trading_days < 1:
        raise ValueError("Balance, target %, and remaining days must be positive.")
    target_profit = initial_balance * (profit_target_pct / 100.0)
    target_balance = initial_balance + target_profit
    earned = current_balance - initial_balance
    remaining_profit = max(0.0, target_profit - earned)
    progress_pct = min(100.0, max(0.0, (earned / target_profit) * 100.0))
    req_daily = remaining_profit / remaining_trading_days
    return CalcResult(
        name="Challenge Target & Progress",
        primary_value=round(progress_pct, 2),
        unit="% complete",
        formula="Progress % = (Current - Initial) / (Initial × Target%) × 100; Daily Req = Remaining / Days",
        steps=(
            f"Target Equity = ${target_balance:,.2f} (+${target_profit:,.2f})",
            f"Earned = ${earned:+,.2f} ({progress_pct:.2f}% complete) | Remaining = ${remaining_profit:,.2f}",
            f"Required daily profit over {remaining_trading_days} days = ${req_daily:,.2f}/day",
        ),
        details={
            "target_equity": round(target_balance, 2),
            "target_profit": round(target_profit, 2),
            "remaining_profit": round(remaining_profit, 2),
            "progress_pct": round(progress_pct, 2),
            "required_daily_profit": round(req_daily, 2),
        },
    )


def consistency_rule_calc(
    daily_profits: Sequence[float],
    max_single_day_share_pct: float = 30.0,
) -> CalcResult:
    """8. Consistency Rule Calculator."""
    if not daily_profits or max_single_day_share_pct <= 0:
        raise ValueError("Provide at least one trading day P&L and positive share limit.")
    total_profit = sum(float(x) for x in daily_profits)
    best_day = max(float(x) for x in daily_profits)
    if total_profit <= 0:
        return CalcResult(
            name="Consistency Rule",
            primary_value=0.0,
            unit="% best-day share",
            formula="Best Day Share = Best Day Profit / Total Profit × 100",
            steps=(f"Total net profit (${total_profit:,.2f}) is non-positive; consistency share undefined until profitable.",),
            details={"compliant": False, "best_day": round(best_day, 2), "total_profit": round(total_profit, 2)},
            warnings=("Account net profit must be positive to pass consistency rules.",),
        )
    share_pct = (best_day / total_profit) * 100.0
    compliant = share_pct <= max_single_day_share_pct + 1e-9
    needed_total = best_day / (max_single_day_share_pct / 100.0)
    additional_needed = max(0.0, needed_total - total_profit)
    warnings = (
        f"Best day ({share_pct:.1f}%) exceeds {max_single_day_share_pct:.1f}% cap — need ${additional_needed:,.2f} more profit."
        if not compliant
        else ()
    )
    return CalcResult(
        name="Consistency Rule",
        primary_value=round(share_pct, 2),
        unit="% best-day share",
        formula="Share % = Best Day / Total Net Profit × 100 <= Consistency Limit %",
        steps=(
            f"Best day = ${best_day:,.2f}, Total profit = ${total_profit:,.2f} -> Share = {share_pct:.2f}%",
            f"Status: {'COMPLIANT' if compliant else f'VIOLATION (need +${additional_needed:,.2f} additional profit)'}",
        ),
        details={
            "compliant": compliant,
            "best_day": round(best_day, 2),
            "total_profit": round(total_profit, 2),
            "best_day_share_pct": round(share_pct, 2),
            "additional_profit_needed": round(additional_needed, 2),
        },
        warnings=warnings,
    )


def payout_and_split_calc(
    gross_profit: float,
    profit_split_pct: float = 80.0,
    performance_fee_or_tax_pct: float = 0.0,
    refund_challenge_fee: float = 0.0,
) -> CalcResult:
    """10. Payout & 11. Profit Split Calculator."""
    if gross_profit < 0 or not (0 < profit_split_pct <= 100):
        raise ValueError("Gross profit must be non-negative and split in (0, 100].")
    trader_share = gross_profit * (profit_split_pct / 100.0)
    firm_share = gross_profit - trader_share
    net_payout = (trader_share + refund_challenge_fee) * (1.0 - performance_fee_or_tax_pct / 100.0)
    return CalcResult(
        name="Prop Payout & Profit Split",
        primary_value=round(net_payout, 2),
        unit="USD payout",
        formula="Payout = (Gross Profit × Split% + Fee Refund) × (1 - Fee%)",
        steps=(
            f"Gross profit = ${gross_profit:,.2f} -> Trader ({profit_split_pct:.0f}%) = ${trader_share:,.2f} | Firm = ${firm_share:,.2f}",
            f"After fee refund (+${refund_challenge_fee:,.2f}) & deduction ({performance_fee_or_tax_pct:.1f}%): Net Payout = ${net_payout:,.2f}",
        ),
        details={"trader_share": round(trader_share, 2), "firm_share": round(firm_share, 2), "net_payout": round(net_payout, 2)},
    )


def max_prop_lot_size_calc(
    spec: InstrumentSpec,
    remaining_daily_loss_usd: float,
    stop_loss_pips: float,
    current_equity: float,
    entry_price: float,
    prop_leverage: int = 30,
    risk_safety_factor: float = 0.5,
    account_currency: str = "USD",
    fx_rates: Mapping[str, float] | None = None,
) -> CalcResult:
    """12. Maximum Lot Size Under Prop Rules (risk-budget cap & margin cap)."""
    if remaining_daily_loss_usd <= 0 or stop_loss_pips <= 0 or current_equity <= 0 or entry_price <= 0:
        raise ValueError("Remaining loss allowance, SL pips, equity, and price must be positive.")
    pip_val = spec.pip_value_per_lot(price=entry_price, account_currency=account_currency, fx_rates=fx_rates)
    usable_risk = remaining_daily_loss_usd * risk_safety_factor
    risk_lots = usable_risk / (stop_loss_pips * pip_val)

    margin_per_lot = spec.required_margin(
        lots=1.0, price=entry_price, leverage=prop_leverage, account_currency=account_currency, fx_rates=fx_rates
    )
    margin_lots = current_equity / margin_per_lot if margin_per_lot > 0 else 0.0
    max_lots = spec.normalize_lots(min(risk_lots, margin_lots))
    binding = "Daily Risk Cap" if risk_lots <= margin_lots else "Prop Leverage Margin Cap"
    return CalcResult(
        name="Max Lot Size Under Prop Rules",
        primary_value=max_lots,
        unit="lots",
        formula="Max Lots = min(Usable Daily Buffer / (SL Pips × PipVal), Equity / MarginPerLot)",
        steps=(
            f"Risk-capped lots ({risk_safety_factor*100:.0f}% of ${remaining_daily_loss_usd:,.2f} over {stop_loss_pips}p) = {risk_lots:.2f}",
            f"Margin-capped lots (1:{prop_leverage} on ${current_equity:,.2f}) = {margin_lots:.2f}",
            f"Binding cap ({binding}) -> Max Safe Lots = {max_lots:.2f}",
        ),
        details={"risk_capped_lots": round(risk_lots, 2), "margin_capped_lots": round(margin_lots, 2), "max_lots": max_lots, "binding": binding},
    )
