from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from src.core.ai_provider import GeminiProvider
from src.core.risk_manager import RiskConfig
from src.strategy.schema import ConditionGroup, ConditionRule, StrategySpec
from src.strategy.strategy_interpreter import interpret_natural_language_strategy
from src.strategy.visual_builder import explain_strategy_human


@dataclass
class ScreenshotAnalysisResult:
    """Visual setup analysis extracted from a TradingView chart screenshot."""

    visual_observations: str
    identified_levels_and_patterns: list[str]
    clarification_questions: list[str]
    candidate_spec: StrategySpec | None
    used_llm: bool
    disclosure: str = (
        "Screenshot analysis extracts strategy ideas and visual structure ONLY. "
        "It is not historical market data and never fabricates prices or backtest results."
    )
    warnings: list[str] = field(default_factory=list)


SCREENSHOT_SYSTEM_PROMPT = """You are an institutional TradingView price-action & SMC analyst.
Analyze the uploaded chart screenshot and the trader's annotation explanation.
Identify:
1. Visible market structure (BOS, CHOCH, trend direction).
2. Visible liquidity levels (PDH/PDL, equal highs/lows, sweeps).
3. Visible support/resistance, Fair Value Gaps, Order Blocks, or indicators (EMA, RSI, etc.).
4. Any manually drawn lines, zones, arrows, or SL/TP boxes.
5. Missing parameters that must be clarified before backtesting.

CRITICAL RULE: Never invent historical price series or claim backtest performance from a screenshot.
Output valid JSON ONLY:
{
  "visual_observations": "...",
  "identified_levels_and_patterns": ["..."],
  "symbol": "XAUUSD",
  "timeframe": "m15",
  "strategy_type": "declarative|preset_pdh_pdl_sweep|preset_ema_cross|preset_rsi_reversion",
  "long_rules": [{"left": "close", "operator": ">", "right": "ema_20"}],
  "short_rules": [],
  "sl_mode": "atr_multiple|sweep_extreme|swing|fixed_pips",
  "sl_value": 1.5,
  "tp_mode": "rr_multiple",
  "tp_value": 3.0,
  "clarification_questions": ["..."]
}"""


def analyze_chart_screenshot(
    image_bytes: bytes,
    image_mime: str = "image/png",
    user_annotations: str = "",
    default_symbol: str = "XAUUSD",
    provider: GeminiProvider | None = None,
) -> ScreenshotAnalysisResult:
    """Analyze TradingView screenshot + user annotations into structured strategy conditions."""
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")

    prov = provider or GeminiProvider()
    if not prov.is_configured():
        # Safe transparent fallback: rely on user's annotation notes + disclose visual limitation
        if user_annotations.strip():
            draft = interpret_natural_language_strategy(
                description=user_annotations,
                default_symbol=default_symbol,
                provider=prov,
            )
            return ScreenshotAnalysisResult(
                visual_observations=(
                    "Gemini multimodal API key is not configured. Interpreted strategy from your "
                    "written chart annotation notes only; image pixels were not analyzed by an LLM."
                ),
                identified_levels_and_patterns=["Annotation-derived draft (configure GEMINI_API_KEY for vision analysis)"],
                clarification_questions=draft.clarification_questions,
                candidate_spec=draft.candidate_spec,
                used_llm=False,
                warnings=["GEMINI_API_KEY not configured: screenshot vision analysis requires a Gemini API key."],
            )
        return ScreenshotAnalysisResult(
            visual_observations="Image uploaded, but Gemini API key is not configured for multimodal vision analysis.",
            identified_levels_and_patterns=[],
            clarification_questions=[
                "Please describe your marked levels and setup in the Annotations box, or configure GEMINI_API_KEY in `.env`."
            ],
            candidate_spec=None,
            used_llm=False,
            warnings=["GEMINI_API_KEY not configured: cannot inspect screenshot pixels without Gemini API."],
        )

    prompt = "Analyze this TradingView chart screenshot and extract executable strategy conditions."
    if user_annotations.strip():
        prompt += f"\n\nTrader's explanation of markings/annotations:\n{user_annotations.strip()}"

    raw = prov.generate_text(
        prompt=prompt,
        system_instruction=SCREENSHOT_SYSTEM_PROMPT,
        image_bytes=image_bytes,
        image_mime=image_mime,
        temperature=0.1,
    )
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
    spec = StrategySpec(
        strategy_id=f"IMG-{uuid.uuid4().hex[:8]}",
        name=f"Screenshot Setup ({data.get('symbol', default_symbol)})",
        version=1,
        creation_method="ai_nl",
        symbol=str(data.get("symbol", default_symbol)).upper(),
        timeframe=str(data.get("timeframe", "m15")).lower(),
        strategy_type=str(data.get("strategy_type", "declarative")),
        long_entry=ConditionGroup("AND", long_rules),
        short_entry=ConditionGroup("AND", short_rules),
        sl_mode=str(data.get("sl_mode", "atr_multiple")),
        sl_value=float(data.get("sl_value", 1.5)),
        tp_mode=str(data.get("tp_mode", "rr_multiple")),
        tp_value=float(data.get("tp_value", 2.5)),
        risk=RiskConfig(risk_mode="percent", risk_value=1.0),
    )
    spec = StrategySpec(**{**spec.__dict__, "description": explain_strategy_human(spec)})
    return ScreenshotAnalysisResult(
        visual_observations=str(data.get("visual_observations", "")),
        identified_levels_and_patterns=list(data.get("identified_levels_and_patterns", [])),
        clarification_questions=list(data.get("clarification_questions", [])),
        candidate_spec=spec,
        used_llm=True,
    )
