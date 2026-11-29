from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from config.settings import INSTRUMENTS_CONFIG_PATH


@dataclass(frozen=True)
class InstrumentSpec:
    """Immutable broker-specific trading specification for a single instrument."""

    symbol: str
    priority: int
    name: str
    asset_class: str
    base_currency: str
    quote_currency: str
    contract_size: float
    contract_unit: str
    price_decimals: int
    point_size: float
    tick_size: float
    pip_size: float
    pip_definition_note: str
    min_lot: float
    max_lot: float
    lot_step: float
    default_leverage: int
    default_spread_pips: float
    default_commission_per_lot: float
    usd_side: str
    daily_maintenance_break_utc: str
    broker_profile: str = "Raw Spread ECN"

    def _quote_to_account_factor(
        self,
        price: float | None = None,
        account_currency: str = "USD",
        fx_rates: Mapping[str, float] | None = None,
    ) -> float:
        """Convert 1 unit of quote currency into account_currency."""
        acct = account_currency.strip().upper()
        quote = self.quote_currency.upper()
        base = self.base_currency.upper()

        # Step 1: Convert quote currency -> USD
        if quote == "USD":
            quote_to_usd = 1.0
        elif base == "USD":
            if price is None or price <= 0:
                raise ValueError(
                    f"{self.symbol} requires a positive current price to convert "
                    f"{quote} to USD."
                )
            quote_to_usd = 1.0 / float(price)
        else:
            rates = fx_rates or {}
            direct = f"{quote}USD"
            inverse = f"USD{quote}"
            if direct in rates and rates[direct] > 0:
                quote_to_usd = float(rates[direct])
            elif inverse in rates and rates[inverse] > 0:
                quote_to_usd = 1.0 / float(rates[inverse])
            else:
                raise ValueError(
                    f"Missing FX conversion rate for {quote}->USD."
                )

        if acct == "USD":
            return quote_to_usd

        # Step 2: Convert USD -> account_currency
        rates = fx_rates or {}
        usd_to_acct_pair = f"USD{acct}"
        acct_to_usd_pair = f"{acct}USD"
        if usd_to_acct_pair in rates and rates[usd_to_acct_pair] > 0:
            return quote_to_usd * float(rates[usd_to_acct_pair])
        if acct_to_usd_pair in rates and rates[acct_to_usd_pair] > 0:
            return quote_to_usd / float(rates[acct_to_usd_pair])
        raise ValueError(
            f"Missing FX conversion rate for USD->{acct} in fx_rates."
        )

    def value_per_price_move(
        self,
        price_delta: float,
        lots: float = 1.0,
        price: float | None = None,
        account_currency: str = "USD",
        fx_rates: Mapping[str, float] | None = None,
    ) -> float:
        """Monetary value of a given price move for `lots` in account_currency."""
        if lots < 0:
            raise ValueError("Lot size cannot be negative.")
        quote_pnl = float(price_delta) * self.contract_size * float(lots)
        factor = self._quote_to_account_factor(
            price=price, account_currency=account_currency, fx_rates=fx_rates
        )
        return quote_pnl * factor

    def pip_value_per_lot(
        self,
        price: float | None = None,
        account_currency: str = "USD",
        fx_rates: Mapping[str, float] | None = None,
    ) -> float:
        """Value of 1 pip for 1.00 standard lot in account_currency."""
        return self.value_per_price_move(
            price_delta=self.pip_size,
            lots=1.0,
            price=price,
            account_currency=account_currency,
            fx_rates=fx_rates,
        )

    def point_value_per_lot(
        self,
        price: float | None = None,
        account_currency: str = "USD",
        fx_rates: Mapping[str, float] | None = None,
    ) -> float:
        """Value of 1 point for 1.00 standard lot in account_currency."""
        return self.value_per_price_move(
            price_delta=self.point_size,
            lots=1.0,
            price=price,
            account_currency=account_currency,
            fx_rates=fx_rates,
        )

    def tick_value_per_lot(
        self,
        price: float | None = None,
        account_currency: str = "USD",
        fx_rates: Mapping[str, float] | None = None,
    ) -> float:
        """Value of 1 minimum tick for 1.00 standard lot in account_currency."""
        return self.value_per_price_move(
            price_delta=self.tick_size,
            lots=1.0,
            price=price,
            account_currency=account_currency,
            fx_rates=fx_rates,
        )

    def price_diff_to_pips(self, price_diff: float) -> float:
        """Convert an absolute price difference into pips."""
        return float(price_diff) / self.pip_size

    def pips_to_price_diff(self, pips: float) -> float:
        """Convert a pip distance into an absolute price difference."""
        return float(pips) * self.pip_size

    def round_price(self, price: float) -> float:
        """Round price to the instrument's configured decimal precision."""
        return round(float(price), self.price_decimals)

    def normalize_lots(self, raw_lots: float, clamp_min: bool = False) -> float:
        """Floor lot size to valid lot_step within [0 or min_lot, max_lot]."""
        if raw_lots <= 0:
            return 0.0
        steps = int(raw_lots / self.lot_step + 1e-12)
        floored = round(steps * self.lot_step, 8)
        if floored < self.min_lot:
            return self.min_lot if clamp_min else 0.0
        return min(floored, self.max_lot)

    def required_margin(
        self,
        lots: float,
        price: float,
        leverage: int | None = None,
        account_currency: str = "USD",
        fx_rates: Mapping[str, float] | None = None,
    ) -> float:
        """Compute initial margin required in account_currency."""
        if lots <= 0 or price <= 0:
            raise ValueError("Lots and price must be positive for margin calculation.")
        lev = int(leverage or self.default_leverage)
        if lev <= 0:
            raise ValueError("Leverage must be positive.")
        notional_quote = float(lots) * self.contract_size * float(price)
        factor = self._quote_to_account_factor(
            price=price, account_currency=account_currency, fx_rates=fx_rates
        )
        return (notional_quote * factor) / lev

    def to_dict(self) -> dict[str, Any]:
        """Serialize specification as plain dictionary for audit manifests."""
        return {
            "symbol": self.symbol,
            "priority": self.priority,
            "name": self.name,
            "asset_class": self.asset_class,
            "base_currency": self.base_currency,
            "quote_currency": self.quote_currency,
            "contract_size": self.contract_size,
            "contract_unit": self.contract_unit,
            "price_decimals": self.price_decimals,
            "point_size": self.point_size,
            "tick_size": self.tick_size,
            "pip_size": self.pip_size,
            "min_lot": self.min_lot,
            "max_lot": self.max_lot,
            "lot_step": self.lot_step,
            "default_leverage": self.default_leverage,
            "default_spread_pips": self.default_spread_pips,
            "default_commission_per_lot": self.default_commission_per_lot,
            "usd_side": self.usd_side,
            "broker_profile": self.broker_profile,
        }


class InstrumentRegistry:
    """Loads and resolves broker-specific instrument specifications."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path or INSTRUMENTS_CONFIG_PATH
        with self.config_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        self.default_profile: str = raw.get("default_broker_profile", "Raw Spread ECN")
        self.broker_profiles: dict[str, dict[str, Any]] = raw.get("broker_profiles", {})
        self._base_specs: dict[str, InstrumentSpec] = {}
        for sym, payload in raw.get("instruments", {}).items():
            self._base_specs[sym.upper()] = InstrumentSpec(
                symbol=sym.upper(),
                broker_profile=self.default_profile,
                **payload,
            )

    def list_symbols(self) -> list[str]:
        """Return supported symbols sorted by configured research priority."""
        return [
            spec.symbol
            for spec in sorted(self._base_specs.values(), key=lambda s: s.priority)
        ]

    def list_broker_profiles(self) -> list[str]:
        """Return available broker profile names."""
        return list(self.broker_profiles.keys())

    def get(
        self,
        symbol: str,
        broker_profile: str | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> InstrumentSpec:
        """Return an InstrumentSpec with broker profile and custom overrides applied."""
        sym = symbol.strip().upper()
        if sym not in self._base_specs:
            supported = ", ".join(self.list_symbols())
            raise KeyError(
                f"Unsupported instrument '{symbol}'. Supported Forex/Gold instruments: {supported}"
            )
        spec = self._base_specs[sym]
        profile_name = broker_profile or self.default_profile
        if profile_name in self.broker_profiles:
            profile_overrides = self.broker_profiles[profile_name].get("overrides", {}).get(sym, {})
            valid_fields = {
                k: v for k, v in profile_overrides.items() if hasattr(spec, k)
            }
            spec = replace(spec, broker_profile=profile_name, **valid_fields)
        elif broker_profile is not None:
            raise KeyError(f"Unknown broker profile '{broker_profile}'.")

        if overrides:
            valid_custom = {k: v for k, v in overrides.items() if hasattr(spec, k)}
            spec = replace(spec, **valid_custom)
        return spec
