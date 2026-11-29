"""Modular financial calculator suite sharing InstrumentSpec and calculator_engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CalcResult:
    """Standardized output with transparent formula, steps, and warnings."""

    name: str
    primary_value: Any
    unit: str
    formula: str
    steps: tuple[str, ...]
    details: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
