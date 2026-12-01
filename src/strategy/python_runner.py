from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from RestrictedPython import compile_restricted, safe_builtins, utility_builtins
from RestrictedPython.Eval import default_guarded_getitem, default_guarded_getiter
from RestrictedPython.Guards import full_write_guard, guarded_iter_unpack_sequence, safer_getattr

from src.core.instrument_specs import InstrumentSpec
from src.strategy import indicators as ind_lib
from src.strategy.schema import StrategySpec

FORBIDDEN_AST_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "input",
    "exit",
    "quit",
    "os",
    "sys",
    "subprocess",
    "pathlib",
    "shutil",
    "socket",
    "urllib",
    "requests",
    "http",
}


class StrategySecurityError(ValueError):
    """Raised when user Python strategy code violates sandbox security rules."""


@dataclass
class PythonValidationResult:
    valid: bool
    errors: list[str]
    has_on_bar: bool = False
    has_compute_indicators: bool = False


class CausalBarContext:
    """Read-only bar-by-bar view preventing any future candle access."""

    def __init__(self, df: pd.DataFrame, index: int, inst_spec: InstrumentSpec) -> None:
        self._df = df
        self.index = index
        self.spec = inst_spec
        self._row = df.iloc[index]
        self.pending_signal: dict[str, Any] | None = None
        self.exit_requested: str | None = None
        self.cancel_pending_requested: bool = False

    @property
    def bar(self) -> dict[str, Any]:
        return self._row.to_dict()

    def get(self, column: str, bars_ago: int = 0) -> Any:
        if bars_ago < 0:
            raise StrategySecurityError("Future candle access (bars_ago < 0) is strictly prohibited.")
        target = self.index - bars_ago
        if target < 0:
            return np.nan
        return self._df[column].iloc[target]

    def history(self, lookback: int = 20) -> pd.DataFrame:
        if lookback <= 0:
            raise ValueError("lookback must be positive.")
        start = max(0, self.index - lookback + 1)
        return self._df.iloc[start : self.index + 1].copy()

    def buy(
        self,
        stop_loss: float,
        take_profit: float | None = None,
        reason: str = "Python strategy buy",
        order_type: str | None = None,
        order_price: float | None = None,
        expiry_bars: int | None = None,
        lots: float | None = None,
    ) -> None:
        self.pending_signal = {
            "direction": "long",
            "stop_loss": float(stop_loss),
            "take_profit": float(take_profit) if take_profit is not None else None,
            "reason": str(reason),
            "order_type": str(order_type).lower() if order_type is not None else None,
            "order_price": float(order_price) if order_price is not None else None,
            "expiry_bars": int(expiry_bars) if expiry_bars is not None else None,
            "lots": float(lots) if lots is not None else None,
        }

    def sell(
        self,
        stop_loss: float,
        take_profit: float | None = None,
        reason: str = "Python strategy sell",
        order_type: str | None = None,
        order_price: float | None = None,
        expiry_bars: int | None = None,
        lots: float | None = None,
    ) -> None:
        self.pending_signal = {
            "direction": "short",
            "stop_loss": float(stop_loss),
            "take_profit": float(take_profit) if take_profit is not None else None,
            "reason": str(reason),
            "order_type": str(order_type).lower() if order_type is not None else None,
            "order_price": float(order_price) if order_price is not None else None,
            "expiry_bars": int(expiry_bars) if expiry_bars is not None else None,
            "lots": float(lots) if lots is not None else None,
        }

    def close_position(self, direction: str = "both") -> None:
        self.exit_requested = direction.lower()

    def cancel_pending(self) -> None:
        self.cancel_pending_requested = True


def validate_python_strategy_ast(code: str) -> PythonValidationResult:
    """Static AST security and structure validation before compilation."""
    errors: list[str] = []
    if not code or not code.strip():
        return PythonValidationResult(valid=False, errors=["Strategy code is empty."])

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return PythonValidationResult(valid=False, errors=[f"SyntaxError line {exc.lineno}: {exc.msg}"])

    has_on_bar = False
    has_compute = False

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            errors.append(
                f"Line {node.lineno}: 'import' statements are disabled in sandbox. "
                "Pre-approved modules `np`, `pd`, `math`, and `ind` (indicators) are already provided."
            )
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_AST_NAMES:
            errors.append(f"Line {node.lineno}: Use of restricted identifier '{node.id}' is not allowed.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            errors.append(f"Line {node.lineno}: Dunder attribute access '{node.attr}' is prohibited.")
        elif isinstance(node, ast.FunctionDef):
            if node.name == "on_bar":
                has_on_bar = True
            elif node.name == "compute_indicators":
                has_compute = True

    if not has_on_bar:
        errors.append("Strategy must define `def on_bar(ctx, state):` function.")

    return PythonValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        has_on_bar=has_on_bar,
        has_compute_indicators=has_compute,
    )


def _safe_write_guard(obj: Any) -> Any:
    """Allow safe container/DataFrame item writes while guarding arbitrary objects."""
    if isinstance(obj, (pd.DataFrame, pd.Series, dict, list)):
        return obj
    return full_write_guard(obj)


def _restricted_env() -> dict[str, Any]:
    allowed_builtins = {
        **safe_builtins,
        **utility_builtins,
        "abs": abs,
        "min": min,
        "max": max,
        "round": round,
        "sum": sum,
        "any": any,
        "all": all,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "float": float,
        "int": int,
        "bool": bool,
        "str": str,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "ValueError": ValueError,
    }
    return {
        "__builtins__": allowed_builtins,
        "_getitem_": default_guarded_getitem,
        "_getiter_": default_guarded_getiter,
        "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
        "_getattr_": safer_getattr,
        "_write_": _safe_write_guard,
        "_inplacevar_": lambda op, x, y: (
            x + y if op == "+=" else
            x - y if op == "-=" else
            x * y if op == "*=" else
            x / y if op == "/=" else x
        ),
        "np": np,
        "pd": pd,
        "math": math,
        "ind": ind_lib,
    }


def compile_and_run_python_strategy(
    code: str,
    df: pd.DataFrame,
    strat: StrategySpec,
    inst_spec: InstrumentSpec,
) -> tuple[pd.DataFrame, list[dict[str, Any]], pd.Series, pd.Series]:
    """Validate, compile under RestrictedPython, and execute strategy causally bar-by-bar."""
    val = validate_python_strategy_ast(code)
    if not val.valid:
        raise StrategySecurityError("\n".join(val.errors))

    byte_code = compile_restricted(code, filename="<user_strategy>", mode="exec")
    env = _restricted_env()
    exec(byte_code, env)

    work_df = df.copy()
    if "compute_indicators" in env and callable(env["compute_indicators"]):
        custom_df = env["compute_indicators"](work_df.copy(), strat.params)
        if not isinstance(custom_df, pd.DataFrame) or len(custom_df) != len(work_df):
            raise ValueError("`compute_indicators(df, params)` must return a DataFrame with identical row count.")
        work_df = custom_df

    on_bar_fn = env["on_bar"]
    state: dict[str, Any] = {}
    signals: list[dict[str, Any]] = []
    long_exit = pd.Series(False, index=work_df.index)
    short_exit = pd.Series(False, index=work_df.index)
    cancel_pending = pd.Series(False, index=work_df.index)

    for i in range(len(work_df)):
        ctx = CausalBarContext(work_df, i, inst_spec)
        on_bar_fn(ctx, state)
        if ctx.pending_signal is not None:
            signals.append({"bar_index": i, **ctx.pending_signal})
        if ctx.exit_requested in ("long", "both"):
            long_exit.iloc[i] = True
        if ctx.exit_requested in ("short", "both"):
            short_exit.iloc[i] = True
        if ctx.cancel_pending_requested:
            cancel_pending.iloc[i] = True

    work_df.attrs["_py_cancel_pending"] = cancel_pending
    return work_df, signals, long_exit, short_exit


DEFAULT_PYTHON_STRATEGY_TEMPLATE = '''"""
Custom Causal Python Strategy Template
Available pre-loaded globals: `np`, `pd`, `math`, `ind` (indicators module).
Available built-in enriched columns on `ctx.bar` / `ctx.get(col, bars_ago)`:
  open, high, low, close, volume, pdh, pdl, pwh, pwl, ema_20, ema_50, ema_200,
  rsi, atr, macd, macd_signal, bb_upper, bb_lower, swing_high, swing_low,
  bos_bull, bos_bear, choch_bull, choch_bear, sweep_pdl_bull, sweep_pdh_bear.
"""

def compute_indicators(df, params):
    fast_len = int(params.get("fast_ema", 12))
    slow_len = int(params.get("slow_ema", 26))
    df["custom_fast"] = ind.ema(df["close"], fast_len)
    df["custom_slow"] = ind.ema(df["close"], slow_len)
    return df


def on_bar(ctx, state):
    if ctx.index < 30:
        return
    atr_val = ctx.get("atr")
    if math.isnan(atr_val) or atr_val <= 0:
        return

    fast_now = ctx.get("custom_fast", 0)
    slow_now = ctx.get("custom_slow", 0)
    fast_prev = ctx.get("custom_fast", 1)
    slow_prev = ctx.get("custom_slow", 1)
    close_px = ctx.get("close", 0)

    if fast_prev <= slow_prev and fast_now > slow_now and close_px > ctx.get("ema_200", 0):
        sl = close_px - 1.5 * atr_val
        tp = close_px + 3.0 * atr_val
        ctx.buy(stop_loss=sl, take_profit=tp, reason="Custom EMA Cross Long")
    elif fast_prev >= slow_prev and fast_now < slow_now and close_px < ctx.get("ema_200", 0):
        sl = close_px + 1.5 * atr_val
        tp = close_px - 3.0 * atr_val
        ctx.sell(stop_loss=sl, take_profit=tp, reason="Custom EMA Cross Short")
'''
