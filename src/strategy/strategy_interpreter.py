from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from src.core.ai_provider import GeminiProvider
from src.core.risk_manager import RiskConfig
from src.strategy.schema import ConditionGroup, ConditionRule, StrategySpec, TradeManagementSpec
from src.strategy.visual_builder import explain_strategy_human


@dataclass
class InterpretationDraft:
    """Structured AI interpretation awaiting clarification and explicit user approval."""

    summary: str
    detected_elements: dict[str, Any]
    missing_or_ambiguous: list[str]
    clarification_questions: list[str]
    candidate_spec: StrategySpec
    used_llm: bool
    warnings: list[str] = field(default_factory=list)


INTERPRETER_SYSTEM_PROMPT = """You are a senior quantitative trading strategy architect.
Convert the trader's natural language strategy into a JSON object matching these fields:
{
  "summary": "concise summary",
  "symbol": "XAUUSD|EURUSD|GBPUSD|USDJPY|USDCHF|USDCAD|AUDUSD|NZDUSD",
  "timeframe": "m1|m5|m15|m30|h1|h4|d1",
  "direction": "long|short|both",
  "strategy_type": "declarative|preset_pdh_pdl_sweep|preset_ema_cross|preset_rsi_reversion",
  "long_rules": [{"left": "...", "operator": ">|<|>=|<=|==|cross_above|cross_below|is_true", "right": "...", "timeframe": null}],
  "short_rules": [...],
  "sl_mode": "fixed_pips|atr_multiple|swing|sweep_extreme",
  "sl_value": 1.5,
  "tp_mode": "rr_multiple|fixed_pips|atr_multiple",
  "tp_value": 3.0,
  "risk_pct": 1.0,
  "allowed_sessions": [],
  "missing_or_ambiguous": ["list of unclear parameters"],
  "clarification_questions": ["specific questions to ask trader before backtesting"]
}
Available condition columns: close, open, high, low, ema_20, ema_50, ema_200, sma_20, sma_50, sma_200, rsi, macd, macd_signal, macd_hist, atr, bb_upper, bb_lower, pdh, pdl, pwh, pwl, swing_high, swing_low, bos_bull, bos_bear, choch_bull, choch_bear, sweep_pdl_bull, sweep_pdh_bear, sweep_swing_low_bull, sweep_swing_high_bear, fvg_bull, fvg_bear, in_bull_fvg, in_bear_fvg, in_bull_ob, in_bear_ob, near_support, near_resistance, bullish_engulfing, bearish_engulfing, bullish_pinbar, bearish_pinbar, in_london, in_new_york, in_tokyo, in_sydney, is_london_ny_overlap.
Output valid JSON ONLY."""


def _deterministic_interpret(description: str, default_symbol: str = "XAUUSD") -> InterpretationDraft:
    """Transparent rule-based parser when Gemini API key is not configured."""
    txt = description.lower()
    sym = default_symbol
    for candidate in ("XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD"):
        if candidate.lower() in txt or (candidate == "XAUUSD" and "gold" in txt):
            sym = candidate
            break

    tf = "m15"
    for candidate_tf in ("m1", "m5", "m15", "m30", "h1", "h4", "d1"):
        if re.search(rf"\b{candidate_tf}\b", txt):
            tf = candidate_tf
            break

    rr_match = re.search(r"1\s*:\s*(\d+(?:\.\d+)?)\s*rr", txt) or re.search(r"(\d+(?:\.\d+)?)\s*r\b", txt)
    tp_rr = float(rr_match.group(1)) if rr_match else 2.5

    missing: list[str] = []
    questions: list[str] = []
    if not any(s in txt for s in ("london", "new york", "ny", "tokyo", "sydney", "session")):
        missing.append("Trading session filter not specified")
        questions.append("Should entries be restricted to specific sessions (e.g., London, New York, or All)?")
    if not re.search(r"(\d+(?:\.\d+)?)\s*%", txt):
        missing.append("Risk percentage per trade not specified")
        questions.append("What risk per trade (%) should be used (defaulting to 1.0%)?")
    if "spread" not in txt and "max trades" not in txt:
        questions.append("How many maximum trades per day should be allowed (defaulting to 3)?")

    sessions: list[str] = []
    if "london" in txt:
        sessions.append("London")
    if "new york" in txt or " ny " in f" {txt} ":
        sessions.append("New York")

    if ("sweep" in txt or "pdl" in txt or "previous day" in txt) and ("structure" in txt or "bos" in txt or "choch" in txt):
        spec = StrategySpec(
            strategy_id=f"AI-{uuid.uuid4().hex[:8]}",
            name="AI Interpreted Liquidity Sweep + Structure",
            version=1,
            creation_method="ai_nl",
            symbol=sym,
            timeframe=tf,
            strategy_type="preset_pdh_pdl_sweep",
            params={"confirm_window_bars": 12, "require_bos": True},
            sl_mode="sweep_extreme",
            sl_value=5.0,
            tp_mode="rr_multiple",
            tp_value=tp_rr,
            risk=RiskConfig(risk_mode="percent", risk_value=1.0, max_trades_per_day=3, allowed_sessions=tuple(sessions)),
        )
        missing.append("Stop loss buffer beyond sweep extreme not specified (default 5 pips)")
        questions.append("How many pips buffer should be placed beyond the sweep low/high (default 5.0 pips)?")
    elif "rsi" in txt:
        spec = StrategySpec(
            strategy_id=f"AI-{uuid.uuid4().hex[:8]}",
            name="AI Interpreted RSI Strategy",
            version=1,
            creation_method="ai_nl",
            symbol=sym,
            timeframe=tf,
            strategy_type="preset_rsi_reversion",
            params={"rsi_period": 14, "rsi_oversold": 30.0, "rsi_overbought": 70.0, "use_trend_filter": "ema" in txt or "trend" in txt},
            sl_mode="atr_multiple",
            sl_value=1.5,
            tp_mode="rr_multiple",
            tp_value=tp_rr,
            risk=RiskConfig(risk_mode="percent", risk_value=1.0, max_trades_per_day=5, allowed_sessions=tuple(sessions)),
        )
    else:
        long_rules = [ConditionRule("close", ">", "ema_20"), ConditionRule("ema_20", ">", "ema_50")]
        short_rules = [ConditionRule("close", "<", "ema_20"), ConditionRule("ema_20", "<", "ema_50")]
        spec = StrategySpec(
            strategy_id=f"AI-{uuid.uuid4().hex[:8]}",
            name="AI Interpreted Trend Strategy",
            version=1,
            creation_method="ai_nl",
            symbol=sym,
            timeframe=tf,
            strategy_type="declarative",
            long_entry=ConditionGroup("AND", tuple(long_rules)),
            short_entry=ConditionGroup("AND", tuple(short_rules)),
            sl_mode="atr_multiple",
            sl_value=1.5,
            tp_mode="rr_multiple",
            tp_value=tp_rr,
            risk=RiskConfig(risk_mode="percent", risk_value=1.0, max_trades_per_day=5, allowed_sessions=tuple(sessions)),
        )
        if not ("ema" in txt or "moving average" in txt):
            missing.append("Exact entry trigger indicator not explicitly matched; proposed EMA(20/50) trend draft")
            questions.append("Which exact entry trigger do you want (e.g., EMA cross, RSI, PDH/PDL sweep, BOS, FVG)?")

    spec = StrategySpec(**{**spec.__dict__, "description": explain_strategy_human(spec)})
    return InterpretationDraft(
        summary=f"Parsed draft on {sym} {tf.upper()} targeting 1:{tp_rr} RR (deterministic parser — configure GEMINI_API_KEY for full LLM parsing).",
        detected_elements={"symbol": sym, "timeframe": tf, "tp_rr": tp_rr, "sessions": sessions},
        missing_or_ambiguous=missing,
        clarification_questions=questions,
        candidate_spec=spec,
        used_llm=False,
        warnings=["GEMINI_API_KEY not found; used deterministic parser fallback. Review all rules carefully before approving."],
    )


def interpret_natural_language_strategy(
    description: str,
    clarifications: str = "",
    default_symbol: str = "XAUUSD",
    provider: GeminiProvider | None = None,
) -> InterpretationDraft:
    """Interpret natural-language strategy description into an auditable draft StrategySpec."""
    if not description or not description.strip():
        raise ValueError("Please enter a strategy description.")

    prov = provider or GeminiProvider()
    if not prov.is_configured():
        combined = f"{description}\nClarifications: {clarifications}" if clarifications.strip() else description
        return _deterministic_interpret(combined, default_symbol=default_symbol)

    prompt = f"Strategy description:\n{description.strip()}"
    if clarifications.strip():
        prompt += f"\n\nTrader clarifications:\n{clarifications.strip()}"

    raw = prov.generate_text(prompt=prompt, system_instruction=INTERPRETER_SYSTEM_PROMPT, temperature=0.1)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    data = json.loads(cleaned)

    long_rules = tuple(
        ConditionRule(r["left"], r["operator"], r.get("right"), r.get("timeframe"))
        for r in data.get("long_rules", [])
    )
    short_rules = tuple(
        ConditionRule(r["left"], r["operator"], r.get("right"), r.get("timeframe"))
        for r in data.get("short_rules", [])
    )
    htfs = tuple(sorted({r.timeframe for r in (*long_rules, *short_rules) if r.timeframe}))
    spec = StrategySpec(
        strategy_id=f"AI-{uuid.uuid4().hex[:8]}",
        name=f"AI: {data.get('summary', 'Custom Strategy')[:48]}",
        version=1,
        creation_method="ai_nl",
        symbol=str(data.get("symbol", default_symbol)).upper(),
        timeframe=str(data.get("timeframe", "m15")).lower(),
        higher_timeframes=htfs,
        strategy_type=str(data.get("strategy_type", "declarative")),
        long_entry=ConditionGroup("AND", long_rules),
        short_entry=ConditionGroup("AND", short_rules),
        sl_mode=str(data.get("sl_mode", "atr_multiple")),
        sl_value=float(data.get("sl_value", 1.5)),
        tp_mode=str(data.get("tp_mode", "rr_multiple")),
        tp_value=float(data.get("tp_value", 2.5)),
        risk=RiskConfig(
            risk_mode="percent",
            risk_value=float(data.get("risk_pct", 1.0)),
            allowed_sessions=tuple(data.get("allowed_sessions", [])),
        ),
    )
    spec = StrategySpec(**{**spec.__dict__, "description": explain_strategy_human(spec)})
    return InterpretationDraft(
        summary=str(data.get("summary", spec.name)),
        detected_elements=data,
        missing_or_ambiguous=list(data.get("missing_or_ambiguous", [])),
        clarification_questions=list(data.get("clarification_questions", [])),
        candidate_spec=spec,
        used_llm=True,
    )
