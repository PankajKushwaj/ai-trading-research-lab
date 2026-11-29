import io
import json

import openpyxl
import pandas as pd
import pytest

from src.analytics.ai_analyst import analyze_backtest_with_ai
from src.analytics.optimization_engine import run_parameter_search, run_walk_forward_analysis
from src.analytics.prop_firm_simulator import PropFirmRules, simulate_prop_firm_challenge
from src.analytics.report_generator import (
    export_backtest_excel_bytes,
    export_backtest_pdf_bytes,
    export_prop_evaluation_pdf_bytes,
    export_trades_csv_bytes,
)
from src.core.ai_provider import GeminiProvider
from src.data.data_manager import DataManager
from src.strategy.strategy_engine import get_builtin_presets


def _tr(day_in: str, day_out: str, pnl: float, r: float = 1.0):
    return {
        "entry_time_utc": day_in,
        "exit_time_utc": day_out,
        "net_pnl_usd": pnl,
        "r_multiple": r,
        "trading_costs_usd": 5.0,
        "direction": "long",
        "entry_price": 2600.0,
        "exit_price": 2610.0,
        "position_size_lots": 1.0,
        "exit_reason": "TP" if pnl > 0 else "SL",
        "session_name": "London",
    }


def test_prop_firm_simulator_pass_and_violations():
    rules = PropFirmRules(
        name="Test 8% Challenge",
        starting_balance=100_000.0,
        profit_target_pct=8.0,
        daily_dd_pct=5.0,
        max_overall_dd_pct=10.0,
        min_trading_days=4,
    )
    passing_trades = [
        _tr("2025-02-03T09:00:00+00:00", "2025-02-03T11:00:00+00:00", 2000.0, 2.0),
        _tr("2025-02-04T09:00:00+00:00", "2025-02-04T11:00:00+00:00", 2000.0, 2.0),
        _tr("2025-02-05T09:00:00+00:00", "2025-02-05T11:00:00+00:00", 2000.0, 2.0),
        _tr("2025-02-06T09:00:00+00:00", "2025-02-06T11:00:00+00:00", 2500.0, 2.5),
    ]
    res_pass = simulate_prop_firm_challenge(passing_trades, rules)
    assert res_pass.passed is True
    assert res_pass.status == "PASSED"

    # Daily DD breach (-$5,500 in one day > 5%)
    fail_daily = simulate_prop_firm_challenge(
        [_tr("2025-02-03T09:00:00+00:00", "2025-02-03T11:00:00+00:00", -5500.0, -5.5)],
        rules,
    )
    assert fail_daily.status == "FAILED"
    assert fail_daily.daily_violations == 1

    # Trailing DD breach: +$4,000 peak (104k), floor moves to 98k on 6% trailing; drop -$6,500 -> 97.5k < 98k
    trailing_rules = PropFirmRules(
        starting_balance=100_000.0,
        profit_target_pct=10.0,
        daily_dd_pct=10.0,
        max_overall_dd_pct=6.0,
        trailing_dd=True,
        min_trading_days=2,
    )
    fail_trail = simulate_prop_firm_challenge(
        [
            _tr("2025-02-03T09:00:00+00:00", "2025-02-03T11:00:00+00:00", 4000.0),
            _tr("2025-02-04T09:00:00+00:00", "2025-02-04T11:00:00+00:00", -6500.0),
        ],
        trailing_rules,
    )
    assert fail_trail.status == "FAILED"
    assert fail_trail.overall_dd_violations == 1

    # Consistency & Weekend Holding violation
    strict_rules = PropFirmRules(
        starting_balance=100_000.0,
        profit_target_pct=8.0,
        consistency_max_day_share_pct=30.0,
        block_weekend_holding=True,
        min_trading_days=2,
    )
    fail_strict = simulate_prop_firm_challenge(
        [
            _tr("2025-02-07T18:00:00+00:00", "2025-02-10T08:00:00+00:00", 7000.0),
            _tr("2025-02-11T09:00:00+00:00", "2025-02-11T11:00:00+00:00", 1000.0),
        ],
        strict_rules,
    )
    assert fail_strict.status == "FAILED"
    assert fail_strict.other_violations >= 2


def test_optimization_and_walk_forward_on_real_data():
    mgr = DataManager()
    df = mgr.load_candles("XAUUSD", "h1", start_utc="2025-06-01", end_utc="2026-10-18")
    strat = get_builtin_presets("XAUUSD", "h1")["EMA 20/50 Crossover + ATR Risk"]

    rep = run_parameter_search(
        df=df,
        base_strategy=strat,
        sl_values=[1.0, 2.0],
        tp_values=[2.0, 3.0],
        risk_values=[1.0],
        mode="grid",
    )
    assert len(rep.results_table) == 4
    assert rep.recommended_row is not None

    folds, _ = run_walk_forward_analysis(
        df=df,
        base_strategy=strat,
        sl_values=[1.0, 2.0],
        tp_values=[2.0, 3.0],
        n_folds=2,
    )
    assert len(folds) == 2


def test_ai_analyst_and_report_exports():
    run_row = {
        "backtest_id": "BT-TEST-001",
        "symbol": "XAUUSD",
        "timeframe": "h1",
        "dataset_id": "XAUUSD_h1",
        "dataset_start_utc": "2025-01-01T00:00:00+00:00",
        "dataset_end_utc": "2025-12-31T23:00:00+00:00",
        "strategy_id": "preset_ema_cross",
        "strategy_version": 1,
        "software_version": "0.7.0-phase7",
        "metrics_json": json.dumps({"total_trades": 20, "win_rate_pct": 45.0, "net_profit_usd": -250.0, "profit_factor": 0.85, "max_drawdown_pct": 12.0, "total_trading_costs_usd": 80.0, "gross_profit_usd": 900.0}),
        "execution_assumptions_json": json.dumps({"spread_pips": 1.8, "commission_per_lot": 6.0, "ambiguous_bar_policy": "conservative_sl_first", "ltf_timeframe": "m1"}),
        "backtest_config_json": json.dumps({"initial_balance": 10000.0}),
    }
    trades = [
        _tr("2025-02-03T09:00:00+00:00", "2025-02-03T11:00:00+00:00", 200.0, 2.0),
        _tr("2025-02-04T09:00:00+00:00", "2025-02-04T11:00:00+00:00", -450.0, -1.5),
    ]

    rep_fb = analyze_backtest_with_ai(run_row, trades, provider=GeminiProvider(api_key=""))
    assert rep_fb.used_llm is False
    assert "never guarantee future profitability" in rep_fb.hypotheses_disclaimer.lower()
    assert len(rep_fb.deterministic_findings) >= 1

    csv_b = export_trades_csv_bytes(trades)
    assert b"entry_time_utc" in csv_b

    xlsx_b = export_backtest_excel_bytes(run_row, trades)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_b))
    assert set(wb.sheetnames) == {"Summary", "Trades", "Breakdowns", "Audit_Config"}

    pdf_b = export_backtest_pdf_bytes(run_row, trades)
    assert pdf_b.startswith(b"%PDF-")

    sim = simulate_prop_firm_challenge(trades, PropFirmRules())
    prop_pdf = export_prop_evaluation_pdf_bytes(sim)
    assert prop_pdf.startswith(b"%PDF-")
