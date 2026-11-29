from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Sequence

import pandas as pd


@dataclass(frozen=True)
class PropFirmRules:
    """Configurable prop firm evaluation rule set."""

    name: str = "Standard 2-Step Challenge"
    starting_balance: float = 100_000.0
    profit_target_pct: float = 8.0
    daily_dd_pct: float = 5.0
    max_overall_dd_pct: float = 10.0
    trailing_dd: bool = False
    lock_trailing_at_initial: bool = True
    daily_dd_basis: str = "higher_of_balance_or_equity"  # 'balance' | 'equity' | 'higher_of_balance_or_equity'
    min_trading_days: int = 4
    max_trading_days: int = 30
    risk_per_trade_pct: float | None = None  # If set, rescales R-multiples to this risk %
    max_open_risk_pct: float | None = 2.0
    consistency_max_day_share_pct: float | None = None  # e.g. 30.0 or 40.0
    block_weekend_holding: bool = False
    news_blackout_windows_utc: tuple[tuple[str, str], ...] = ()  # e.g. (("2025-01-10T13:25:00+00:00", "2025-01-10T13:35:00+00:00"),)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PropFirmSimulationResult:
    """Complete evaluation outcome, daily log, and rule violation history."""

    profile_name: str
    status: str  # 'PASSED' | 'FAILED' | 'IN_PROGRESS'
    passed: bool
    starting_balance: float
    final_balance: float
    net_profit_usd: float
    profit_target_usd: float
    profit_target_progress_pct: float
    remaining_allowable_loss_usd: float
    trading_days_count: int
    total_trades_evaluated: int
    best_trading_day_usd: float
    worst_trading_day_usd: float
    max_daily_loss_usd: float
    max_overall_dd_usd: float
    daily_violations: int
    overall_dd_violations: int
    other_violations: int
    violation_history: list[dict[str, str]] = field(default_factory=list)
    daily_summary: list[dict[str, Any]] = field(default_factory=list)


def get_default_prop_profiles() -> dict[str, PropFirmRules]:
    """Return representative configurable prop firm rule presets."""
    return {
        "Standard 2-Step (8% Target / 5% Daily / 10% Static)": PropFirmRules(
            name="Standard 2-Step (8% Target / 5% Daily / 10% Static)",
            starting_balance=100_000.0,
            profit_target_pct=8.0,
            daily_dd_pct=5.0,
            max_overall_dd_pct=10.0,
            trailing_dd=False,
            min_trading_days=4,
            max_trading_days=30,
        ),
        "1-Step Trailing (10% Target / 4% Daily / 6% Trailing)": PropFirmRules(
            name="1-Step Trailing (10% Target / 4% Daily / 6% Trailing)",
            starting_balance=100_000.0,
            profit_target_pct=10.0,
            daily_dd_pct=4.0,
            max_overall_dd_pct=6.0,
            trailing_dd=True,
            lock_trailing_at_initial=True,
            min_trading_days=5,
            max_trading_days=45,
            consistency_max_day_share_pct=35.0,
        ),
        "Strict Funded (5% Daily / 8% Static / No Weekends / 30% Consistency)": PropFirmRules(
            name="Strict Funded (5% Daily / 8% Static / No Weekends / 30% Consistency)",
            starting_balance=100_000.0,
            profit_target_pct=6.0,
            daily_dd_pct=5.0,
            max_overall_dd_pct=8.0,
            trailing_dd=False,
            min_trading_days=5,
            max_trading_days=30,
            consistency_max_day_share_pct=30.0,
            block_weekend_holding=True,
        ),
    }


def simulate_prop_firm_challenge(
    trades: Sequence[dict[str, Any]],
    rules: PropFirmRules,
) -> PropFirmSimulationResult:
    """Evaluate a chronological sequence of trades against configurable prop firm rules."""
    if rules.starting_balance <= 0:
        raise ValueError("Starting balance must be positive.")

    ordered = sorted(trades, key=lambda t: str(t["exit_time_utc"]))
    balance = float(rules.starting_balance)
    peak_balance = balance
    target_profit = rules.starting_balance * (rules.profit_target_pct / 100.0)
    target_balance = rules.starting_balance + target_profit
    overall_dd_amt = rules.starting_balance * (rules.max_overall_dd_pct / 100.0)

    daily_pnls: dict[str, float] = {}
    daily_start_bal: dict[str, float] = {}
    violations: list[dict[str, str]] = []
    daily_vio = 0
    overall_vio = 0
    other_vio = 0
    max_overall_dd = 0.0
    max_daily_loss = 0.0

    parsed_blackouts: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for s_iso, e_iso in rules.news_blackout_windows_utc:
        parsed_blackouts.append((pd.Timestamp(s_iso), pd.Timestamp(e_iso)))

    for tr in ordered:
        ent_ts = pd.Timestamp(tr["entry_time_utc"])
        ex_ts = pd.Timestamp(tr["exit_time_utc"])
        day_key = ex_ts.date().isoformat()

        if day_key not in daily_start_bal:
            daily_start_bal[day_key] = balance
            daily_pnls[day_key] = 0.0
            if len(daily_start_bal) > rules.max_trading_days:
                other_vio += 1
                violations.append(
                    {
                        "timestamp_utc": ex_ts.isoformat(),
                        "rule": "Max Trading Days",
                        "detail": f"Exceeded {rules.max_trading_days} trading days (day #{len(daily_start_bal)}).",
                    }
                )
                break

        # Compute trade P&L (either scaled by configured risk_per_trade_pct & R-multiple, or raw USD)
        if rules.risk_per_trade_pct is not None and tr.get("r_multiple") is not None:
            trade_pnl = balance * (rules.risk_per_trade_pct / 100.0) * float(tr["r_multiple"])
            if rules.max_open_risk_pct is not None and rules.risk_per_trade_pct > rules.max_open_risk_pct:
                other_vio += 1
                violations.append(
                    {
                        "timestamp_utc": ent_ts.isoformat(),
                        "rule": "Max Open Risk",
                        "detail": f"Trade risk {rules.risk_per_trade_pct}% exceeds {rules.max_open_risk_pct}%.",
                    }
                )
        else:
            trade_pnl = float(tr["net_pnl_usd"])

        # Weekend holding check (Friday >= 21:00 UTC or spans Fri->Sun/Mon)
        if rules.block_weekend_holding:
            if (ex_ts - ent_ts).total_seconds() > 48 * 3600 or (
                ent_ts.day_of_week <= 4 and ex_ts.day_of_week in (5, 6, 0) and ex_ts.isocalendar().week != ent_ts.isocalendar().week
            ):
                other_vio += 1
                violations.append(
                    {
                        "timestamp_utc": ex_ts.isoformat(),
                        "rule": "Weekend Holding Restricted",
                        "detail": f"Position held across weekend ({ent_ts.isoformat()} -> {ex_ts.isoformat()}).",
                    }
                )

        # News blackout window check
        for b_start, b_end in parsed_blackouts:
            if (b_start <= ent_ts <= b_end) or (b_start <= ex_ts <= b_end):
                other_vio += 1
                violations.append(
                    {
                        "timestamp_utc": ent_ts.isoformat(),
                        "rule": "News Restriction",
                        "detail": f"Trade executed/exited during blackout {b_start.isoformat()}..{b_end.isoformat()}.",
                    }
                )

        balance += trade_pnl
        daily_pnls[day_key] += trade_pnl
        if balance > peak_balance:
            peak_balance = balance

        # Daily drawdown check
        d_ref = daily_start_bal[day_key]
        d_limit = d_ref * (rules.daily_dd_pct / 100.0)
        d_loss = max(0.0, d_ref - balance)
        max_daily_loss = max(max_daily_loss, d_loss)
        if balance <= d_ref - d_limit:
            daily_vio += 1
            violations.append(
                {
                    "timestamp_utc": ex_ts.isoformat(),
                    "rule": "Daily Drawdown",
                    "detail": f"Balance ${balance:,.2f} breached daily floor ${d_ref - d_limit:,.2f} (-{rules.daily_dd_pct}%).",
                }
            )
            break

        # Overall drawdown check (static vs trailing)
        if rules.trailing_dd:
            raw_floor = peak_balance - overall_dd_amt
            overall_floor = min(raw_floor, rules.starting_balance) if rules.lock_trailing_at_initial else raw_floor
            cur_dd = max(0.0, peak_balance - balance)
        else:
            overall_floor = rules.starting_balance - overall_dd_amt
            cur_dd = max(0.0, rules.starting_balance - balance)
        max_overall_dd = max(max_overall_dd, cur_dd)

        if balance <= overall_floor:
            overall_vio += 1
            violations.append(
                {
                    "timestamp_utc": ex_ts.isoformat(),
                    "rule": "Overall Drawdown",
                    "detail": f"Balance ${balance:,.2f} breached {'trailing' if rules.trailing_dd else 'static'} floor ${overall_floor:,.2f}.",
                }
            )
            break

        # Early pass check only if min_trading_days met and no violations
        if balance >= target_balance and len(daily_pnls) >= rules.min_trading_days and (daily_vio + overall_vio + other_vio) == 0:
            # Verify consistency before declaring pass
            net_now = balance - rules.starting_balance
            if rules.consistency_max_day_share_pct is None or (
                net_now > 0 and (max(daily_pnls.values()) / net_now) * 100.0 <= rules.consistency_max_day_share_pct
            ):
                break

    net_profit = balance - rules.starting_balance
    days_count = len(daily_pnls)

    # Post-run consistency & minimum days checks
    if rules.consistency_max_day_share_pct is not None and net_profit > 0 and daily_pnls:
        best_day = max(daily_pnls.values())
        share = (best_day / net_profit) * 100.0
        if share > rules.consistency_max_day_share_pct + 1e-9:
            other_vio += 1
            violations.append(
                {
                    "timestamp_utc": ordered[-1]["exit_time_utc"] if ordered else "",
                    "rule": "Consistency Rule",
                    "detail": f"Best day (${best_day:,.2f}) is {share:.1f}% of net profit (limit {rules.consistency_max_day_share_pct}%).",
                }
            )

    if daily_vio > 0 or overall_vio > 0 or other_vio > 0:
        status = "FAILED"
        passed = False
    elif balance >= target_balance and days_count >= rules.min_trading_days:
        status = "PASSED"
        passed = True
    else:
        status = "IN_PROGRESS"
        passed = False

    # Remaining allowable loss at end
    last_day = list(daily_start_bal.keys())[-1] if daily_start_bal else None
    daily_rem = (
        balance - (daily_start_bal[last_day] * (1.0 - rules.daily_dd_pct / 100.0))
        if last_day
        else rules.starting_balance * (rules.daily_dd_pct / 100.0)
    )
    if rules.trailing_dd:
        ov_floor = min(peak_balance - overall_dd_amt, rules.starting_balance) if rules.lock_trailing_at_initial else (peak_balance - overall_dd_amt)
    else:
        ov_floor = rules.starting_balance - overall_dd_amt
    overall_rem = balance - ov_floor
    remaining_loss = max(0.0, min(daily_rem, overall_rem))

    best_day_val = max(daily_pnls.values()) if daily_pnls else 0.0
    worst_day_val = min(daily_pnls.values()) if daily_pnls else 0.0
    progress = max(0.0, min(100.0, (net_profit / target_profit) * 100.0)) if target_profit > 0 else 0.0

    daily_summary = [
        {"day": d, "pnl_usd": round(p, 2), "day_start_balance": round(daily_start_bal[d], 2)}
        for d, p in daily_pnls.items()
    ]

    return PropFirmSimulationResult(
        profile_name=rules.name,
        status=status,
        passed=passed,
        starting_balance=round(rules.starting_balance, 2),
        final_balance=round(balance, 2),
        net_profit_usd=round(net_profit, 2),
        profit_target_usd=round(target_profit, 2),
        profit_target_progress_pct=round(progress, 2),
        remaining_allowable_loss_usd=round(remaining_loss, 2),
        trading_days_count=days_count,
        total_trades_evaluated=len(ordered),
        best_trading_day_usd=round(best_day_val, 2),
        worst_trading_day_usd=round(worst_day_val, 2),
        max_daily_loss_usd=round(max_daily_loss, 2),
        max_overall_dd_usd=round(max_overall_dd, 2),
        daily_violations=daily_vio,
        overall_dd_violations=overall_vio,
        other_violations=other_vio,
        violation_history=violations,
        daily_summary=daily_summary,
    )
