from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from src.core.risk_manager import RiskConfig


@dataclass(frozen=True)
class TradeManagementSpec:
    """Dynamic exit management rules applied strictly causally bar-by-bar."""

    breakeven_r: float | None = None
    breakeven_offset_pips: float = 0.0
    trailing_mode: str = "none"  # 'none' | 'pips' | 'atr'
    trailing_value: float = 0.0
    partial_close_r: float | None = None
    partial_close_pct: float = 0.0  # 0.0 to 1.0 of initial position size


@dataclass(frozen=True)
class ConditionRule:
    """Single declarative condition node used by Visual / AI / JSON strategies."""

    left: str
    operator: str  # '>', '<', '>=', '<=', '==', 'cross_above', 'cross_below', 'is_true'
    right: str | float | bool | None = None
    timeframe: str | None = None  # Optional HTF prefix (e.g. 'h1', 'd1')


@dataclass(frozen=True)
class ConditionGroup:
    """Boolean group ('AND' / 'OR') of conditions or nested groups."""

    logic: str = "AND"
    rules: tuple[ConditionRule, ...] = ()


@dataclass(frozen=True)
class StrategySpec:
    """Unified strategy specification shared across NL/Visual/Python/Preset methods."""

    strategy_id: str
    name: str
    version: int = 1
    creation_method: str = "preset"  # 'preset' | 'ai_nl' | 'visual' | 'python'
    description: str = ""
    symbol: str = "XAUUSD"
    timeframe: str = "m15"
    higher_timeframes: tuple[str, ...] = ()
    strategy_type: str = "declarative"  # 'declarative' | 'preset_pdh_pdl_sweep' | 'preset_ema_cross' | 'preset_rsi_reversion' | 'python_callable'
    params: dict[str, Any] = field(default_factory=dict)
    long_entry: ConditionGroup = field(default_factory=ConditionGroup)
    short_entry: ConditionGroup = field(default_factory=ConditionGroup)
    long_exit: ConditionGroup = field(default_factory=ConditionGroup)
    short_exit: ConditionGroup = field(default_factory=ConditionGroup)
    order_type: str = "market"  # 'market' | 'limit' | 'stop'
    order_offset_pips: float = 0.0
    order_expiry_bars: int = 10
    sl_mode: str = "atr_multiple"  # 'fixed_pips' | 'atr_multiple' | 'swing' | 'sweep_extreme'
    sl_value: float = 1.5
    tp_mode: str = "rr_multiple"  # 'rr_multiple' | 'fixed_pips' | 'atr_multiple'
    tp_value: float = 2.5
    trade_management: TradeManagementSpec = field(default_factory=TradeManagementSpec)
    risk: RiskConfig = field(default_factory=RiskConfig)
    python_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StrategySpec":
        def _parse_group(raw: dict[str, Any] | None) -> ConditionGroup:
            if not raw:
                return ConditionGroup()
            rules = tuple(ConditionRule(**r) for r in raw.get("rules", []))
            return ConditionGroup(logic=raw.get("logic", "AND"), rules=rules)

        tm_raw = data.get("trade_management") or {}
        rk_raw = data.get("risk") or {}
        if "allowed_sessions" in rk_raw and isinstance(rk_raw["allowed_sessions"], list):
            rk_raw = {**rk_raw, "allowed_sessions": tuple(rk_raw["allowed_sessions"])}

        return cls(
            strategy_id=data["strategy_id"],
            name=data["name"],
            version=int(data.get("version", 1)),
            creation_method=data.get("creation_method", "preset"),
            description=data.get("description", ""),
            symbol=data.get("symbol", "XAUUSD"),
            timeframe=data.get("timeframe", "m15"),
            higher_timeframes=tuple(data.get("higher_timeframes", ())),
            strategy_type=data.get("strategy_type", "declarative"),
            params=dict(data.get("params", {})),
            long_entry=_parse_group(data.get("long_entry")),
            short_entry=_parse_group(data.get("short_entry")),
            long_exit=_parse_group(data.get("long_exit")),
            short_exit=_parse_group(data.get("short_exit")),
            order_type=data.get("order_type", "market"),
            order_offset_pips=float(data.get("order_offset_pips", 0.0)),
            order_expiry_bars=int(data.get("order_expiry_bars", 10)),
            sl_mode=data.get("sl_mode", "atr_multiple"),
            sl_value=float(data.get("sl_value", 1.5)),
            tp_mode=data.get("tp_mode", "rr_multiple"),
            tp_value=float(data.get("tp_value", 2.5)),
            trade_management=TradeManagementSpec(**tm_raw),
            risk=RiskConfig(**rk_raw),
            python_code=data.get("python_code"),
        )

    def describe(self) -> str:
        """Return human-readable summary of the strategy specification."""
        sessions = ", ".join(self.risk.allowed_sessions) if self.risk.allowed_sessions else "All"
        return (
            f"{self.name} (v{self.version}, {self.creation_method}) on {self.symbol} {self.timeframe.upper()} | "
            f"Order={self.order_type.upper()} | SL={self.sl_mode}({self.sl_value}) | "
            f"TP={self.tp_mode}({self.tp_value}) | Risk={self.risk.risk_mode}({self.risk.risk_value}) | "
            f"Sessions={sessions}"
        )
