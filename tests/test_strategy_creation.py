import json
import pandas as pd
import pytest

from src.core.ai_provider import GeminiProvider
from src.core.database_manager import DatabaseManager
from src.core.risk_manager import RiskConfig
from src.engine.backtest_engine import BacktestEngine
from src.engine.execution_engine import ExecutionConfig
from src.strategy.indicators import enrich_market_data
from src.strategy.python_runner import (
    DEFAULT_PYTHON_STRATEGY_TEMPLATE,
    StrategySecurityError,
    validate_python_strategy_ast,
)
from src.strategy.schema import StrategySpec
from src.strategy.screenshot_analyzer import analyze_chart_screenshot
from src.strategy.strategy_interpreter import interpret_natural_language_strategy
from src.strategy.visual_builder import build_visual_strategy_spec, explain_strategy_human


def _sample_ohlcv(periods: int = 80, freq: str = "15min") -> pd.DataFrame:
    ts = pd.date_range("2025-03-03 00:00", periods=periods, freq=freq, tz="UTC")
    base = 2600.0 + pd.Series(range(periods), dtype=float) * 0.4
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": base,
            "high": base + 2.0,
            "low": base - 1.5,
            "close": base + 0.5,
            "volume": [100.0] * periods,
        }
    )


def test_causal_smc_order_blocks_and_sr_enriched():
    df = _sample_ohlcv(60)
    enriched = enrich_market_data(df)
    for col in ("in_bull_ob", "in_bear_ob", "in_bull_fvg", "in_bear_fvg", "near_support", "near_resistance", "sweep_swing_low_bull"):
        assert col in enriched.columns


def test_visual_builder_and_mtf_backtest():
    ltf = _sample_ohlcv(120, "15min")
    htf = _sample_ohlcv(35, "1h")
    spec = build_visual_strategy_spec(
        name="MTF Visual Long",
        symbol="XAUUSD",
        timeframe="m15",
        long_rules=[
            {"timeframe": None, "left": "close", "operator": ">", "right": "ema_20"},
            {"timeframe": "h1", "left": "close", "operator": ">", "right": "ema_20"},
        ],
        short_rules=[],
        sl_mode="fixed_pips",
        sl_value=50.0,
        tp_mode="rr_multiple",
        tp_value=2.0,
    )
    assert spec.higher_timeframes == ("h1",)
    assert "[H1]" in explain_strategy_human(spec)

    res = BacktestEngine().run(
        df=ltf,
        strategy=spec,
        htf_data={"h1": htf},
        execution_config=ExecutionConfig(spread_pips=1.0, commission_per_lot=6.0, use_ltf_resolution=False),
    )
    assert res.analytics.total_trades >= 1


def test_python_strategy_sandbox_and_execution():
    # Reject unsafe imports, file access, dunders, and future bar indexing
    bad_import = validate_python_strategy_ast("import os\ndef on_bar(ctx, state): pass")
    assert not bad_import.valid

    bad_open = validate_python_strategy_ast("def on_bar(ctx, state):\n    open('x.txt')")
    assert not bad_open.valid

    bad_dunder = validate_python_strategy_ast("def on_bar(ctx, state):\n    x = ().__class__")
    assert not bad_dunder.valid

    future_code = "def on_bar(ctx, state):\n    ctx.get('close', -1)"
    df = _sample_ohlcv(40, "1h")
    spec_bad = StrategySpec(
        strategy_id="py_future",
        name="Future Peek",
        creation_method="python",
        symbol="XAUUSD",
        timeframe="h1",
        strategy_type="python_callable",
        python_code=future_code,
    )
    with pytest.raises(StrategySecurityError):
        BacktestEngine().run(df=df, strategy=spec_bad)

    # Valid restricted template runs cleanly
    spec_ok = StrategySpec(
        strategy_id="py_ok",
        name="Valid Custom Python",
        creation_method="python",
        symbol="XAUUSD",
        timeframe="h1",
        strategy_type="python_callable",
        python_code=DEFAULT_PYTHON_STRATEGY_TEMPLATE,
        risk=RiskConfig(risk_mode="fixed_lots", risk_value=0.1),
    )
    res = BacktestEngine().run(df=df, strategy=spec_ok, execution_config=ExecutionConfig(use_ltf_resolution=False))
    assert res.manifest["strategy_id"] == "py_ok"


def test_ai_nl_and_screenshot_with_mock_provider_and_versioning(tmp_path):
    # Deterministic fallback test (explicit missing/clarification detection)
    draft_fb = interpret_natural_language_strategy(
        "Enter a buy trade when price sweeps the previous day's low, closes back above it "
        "and confirms bullish market structure on M5. Place stop loss below the sweep low and target 1:3 RR.",
        provider=GeminiProvider(api_key=""),
    )
    assert draft_fb.candidate_spec.timeframe == "m5"
    assert draft_fb.candidate_spec.tp_value == pytest.approx(3.0)
    assert len(draft_fb.clarification_questions) >= 1

    # Mocked Gemini LLM response test
    class MockGemini(GeminiProvider):
        def is_configured(self) -> bool:
            return True

        def generate_text(self, prompt, system_instruction=None, image_bytes=None, image_mime="image/png", temperature=0.2) -> str:
            if image_bytes is not None:
                return json.dumps(
                    {
                        "visual_observations": "Bullish OB retest after PDL sweep.",
                        "identified_levels_and_patterns": ["PDL Sweep", "Bullish OB"],
                        "symbol": "XAUUSD",
                        "timeframe": "m15",
                        "strategy_type": "declarative",
                        "long_rules": [{"left": "in_bull_ob", "operator": "is_true"}],
                        "short_rules": [],
                        "sl_mode": "atr_multiple",
                        "sl_value": 1.5,
                        "tp_mode": "rr_multiple",
                        "tp_value": 3.0,
                        "clarification_questions": ["Confirm session filter?"],
                    }
                )
            return json.dumps(
                {
                    "summary": "PDL Sweep + Bullish BOS",
                    "symbol": "XAUUSD",
                    "timeframe": "m5",
                    "strategy_type": "preset_pdh_pdl_sweep",
                    "long_rules": [],
                    "short_rules": [],
                    "sl_mode": "sweep_extreme",
                    "sl_value": 5.0,
                    "tp_mode": "rr_multiple",
                    "tp_value": 3.0,
                    "risk_pct": 1.0,
                    "allowed_sessions": ["London", "New York"],
                    "missing_or_ambiguous": [],
                    "clarification_questions": [],
                }
            )

    draft_llm = interpret_natural_language_strategy("Buy PDL sweep", provider=MockGemini())
    assert draft_llm.used_llm is True
    assert draft_llm.candidate_spec.risk.allowed_sessions == ("London", "New York")

    img_res = analyze_chart_screenshot(b"fake-png-bytes", user_annotations="Bullish OB", provider=MockGemini())
    assert img_res.used_llm is True
    assert "never fabricates prices" in img_res.disclosure.lower()

    # Strategy versioning in SQLite
    db = DatabaseManager(db_path=tmp_path / "strat.db")
    v1 = db.save_strategy(draft_llm.candidate_spec, notes="v1")
    v2 = db.save_strategy(draft_llm.candidate_spec, notes="v2")
    assert v1 == 1 and v2 == 2
    assert len(db.get_strategy_versions(draft_llm.candidate_spec.strategy_id)) == 2
