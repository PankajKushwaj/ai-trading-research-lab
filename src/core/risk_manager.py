from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Mapping

import pandas as pd

from src.core.calculator_engine import PositionSizingResult, calculate_position_size
from src.core.instrument_specs import InstrumentSpec


@dataclass(frozen=True)
class RiskConfig:
    """Risk management and position-limit parameters for strategy execution."""

    risk_mode: str = "percent"  # 'percent' | 'fixed_usd' | 'fixed_lots'
    risk_value: float = 1.0
    max_open_positions: int = 1
    max_trades_per_day: int = 5
    max_daily_loss_pct: float | None = None
    max_total_drawdown_pct: float | None = None
    max_open_risk_pct: float | None = None
    allowed_sessions: tuple[str, ...] = ()  # Empty means all sessions allowed


@dataclass
class RiskState:
    """Mutable session/day risk state tracked candle-by-candle during backtesting."""

    initial_balance: float
    current_balance: float
    peak_equity: float
    current_day: date | None = None
    day_start_equity: float = 0.0
    trades_today: int = 0
    daily_halted: bool = False
    drawdown_halted: bool = False
    notes: list[str] = field(default_factory=list)


class RiskManager:
    """Enforces position sizing, daily loss limits, drawdown limits, and position caps."""

    def __init__(self, config: RiskConfig, initial_balance: float) -> None:
        if initial_balance <= 0:
            raise ValueError("Initial balance must be positive.")
        self.config = config
        self.state = RiskState(
            initial_balance=float(initial_balance),
            current_balance=float(initial_balance),
            peak_equity=float(initial_balance),
            day_start_equity=float(initial_balance),
        )

    def on_new_bar(self, timestamp: pd.Timestamp, current_equity: float) -> None:
        """Roll daily counters at UTC date boundary and update peak/drawdown status."""
        bar_day = pd.Timestamp(timestamp).date()
        if self.state.current_day != bar_day:
            self.state.current_day = bar_day
            self.state.day_start_equity = float(current_equity)
            self.state.trades_today = 0
            self.state.daily_halted = False

        if current_equity > self.state.peak_equity:
            self.state.peak_equity = float(current_equity)

        if self.config.max_daily_loss_pct is not None and self.state.day_start_equity > 0:
            daily_dd_pct = (
                (self.state.day_start_equity - current_equity) / self.state.day_start_equity
            ) * 100.0
            if daily_dd_pct >= self.config.max_daily_loss_pct:
                self.state.daily_halted = True

        if self.config.max_total_drawdown_pct is not None and self.state.peak_equity > 0:
            total_dd_pct = (
                (self.state.peak_equity - current_equity) / self.state.peak_equity
            ) * 100.0
            if total_dd_pct >= self.config.max_total_drawdown_pct:
                self.state.drawdown_halted = True

    def can_open_trade(
        self,
        open_positions_count: int,
        open_risk_usd: float,
        proposed_risk_usd: float,
        current_equity: float,
        session_name: str | None = None,
    ) -> tuple[bool, str]:
        """Validate whether a new position satisfies all risk and session constraints."""
        if self.state.drawdown_halted:
            return False, "Max total drawdown limit reached"
        if self.state.daily_halted:
            return False, "Max daily loss limit reached"
        if open_positions_count >= self.config.max_open_positions:
            return False, f"Max open positions ({self.config.max_open_positions}) reached"
        if self.state.trades_today >= self.config.max_trades_per_day:
            return False, f"Max trades per day ({self.config.max_trades_per_day}) reached"
        if self.config.allowed_sessions and session_name:
            if session_name not in self.config.allowed_sessions:
                return False, f"Session '{session_name}' outside allowed sessions"
        if self.config.max_open_risk_pct is not None and current_equity > 0:
            total_open_pct = ((open_risk_usd + proposed_risk_usd) / current_equity) * 100.0
            if total_open_pct > self.config.max_open_risk_pct + 1e-9:
                return False, f"Max open risk ({self.config.max_open_risk_pct}%) exceeded"
        return True, "OK"

    def size_position(
        self,
        spec: InstrumentSpec,
        account_equity: float,
        entry_price: float,
        stop_loss: float | None,
        leverage: int | None = None,
        account_currency: str = "USD",
        fx_rates: Mapping[str, float] | None = None,
    ) -> PositionSizingResult:
        """Compute valid lot size according to RiskConfig."""
        return calculate_position_size(
            spec=spec,
            account_equity=account_equity,
            entry_price=entry_price,
            stop_loss=stop_loss,
            risk_mode=self.config.risk_mode,
            risk_value=self.config.risk_value,
            leverage=leverage,
            account_currency=account_currency,
            fx_rates=fx_rates,
        )

    def record_trade_opened(self) -> None:
        self.state.trades_today += 1

    def record_realized_pnl(self, net_pnl: float) -> None:
        self.state.current_balance += float(net_pnl)
        if self.state.current_balance > self.state.peak_equity:
            self.state.peak_equity = self.state.current_balance
