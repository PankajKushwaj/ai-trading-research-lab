"""
FastAPI backend for AI Trading Research Lab (Vercel Serverless + Local Uvicorn).

Reuses all existing Python trading modules in `src/` without rewriting business logic.
Every endpoint except `/api/health` and `/api/auth/login` is strictly protected by
single-user HMAC-signed HttpOnly cookie authentication (`Pankaj Kushwah`).
"""
from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env", override=False)

from api.auth import (  # noqa: E402
    authenticate_credentials,
    clear_session_cookie,
    create_session_token,
    require_auth,
    set_session_cookie,
)
from api.storage import get_runtime_db_and_data_mgr  # noqa: E402
from config.settings import APP_NAME, APP_VERSION, SUPPORTED_INSTRUMENTS, SUPPORTED_TIMEFRAMES, THEME, TIMEFRAME_MINUTES  # noqa: E402
from src.analytics.ai_analyst import analyze_backtest_with_ai  # noqa: E402
from src.analytics.correlation_engine import analyze_portfolio_usd_exposure, compute_returns_correlation  # noqa: E402
from src.analytics.optimization_engine import run_parameter_search, run_walk_forward_analysis  # noqa: E402
from src.analytics.prop_firm_simulator import PropFirmRules, get_default_prop_profiles, simulate_prop_firm_challenge  # noqa: E402
from src.analytics.report_generator import export_backtest_excel_bytes, export_backtest_pdf_bytes, export_trades_csv_bytes  # noqa: E402
from src.core.calculator_engine import (  # noqa: E402
    calculate_commission,
    calculate_pip_distance,
    calculate_pnl,
    calculate_position_size,
    calculate_spread_cost,
)
from src.core.instrument_specs import InstrumentRegistry  # noqa: E402
from src.engine.backtest_engine import BacktestEngine, ExecutionConfig  # noqa: E402
from src.strategy.python_runner import validate_python_strategy_ast  # noqa: E402
from src.strategy.schema import StrategySpec  # noqa: E402
from src.strategy.screenshot_analyzer import analyze_chart_screenshot  # noqa: E402
from src.strategy.strategy_engine import get_builtin_presets  # noqa: E402
from src.strategy.strategy_interpreter import interpret_natural_language_strategy  # noqa: E402
from src.strategy.visual_builder import build_visual_strategy_spec, explain_strategy_human  # noqa: E402
from src.ui.components.tv_chart_replay import prepare_tv_replay_payload  # noqa: E402

app = FastAPI(title=f"{APP_NAME} API", version=APP_VERSION)
_REGISTRY = InstrumentRegistry()


def _json_safe(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _json_safe(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item"):
        try:
            return _json_safe(obj.item())
        except Exception:
            pass
    if hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except Exception:
            pass
    return obj


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------


class LoginRequest(BaseModel):
    user_id: str
    password: str


class NLStrategyRequest(BaseModel):
    description: str
    clarifications: str = ""
    default_symbol: str = "XAUUSD"


class VisualStrategyRequest(BaseModel):
    name: str
    symbol: str = "XAUUSD"
    timeframe: str = "m15"
    long_rules: list[dict[str, Any]] = Field(default_factory=list)
    short_rules: list[dict[str, Any]] = Field(default_factory=list)
    long_logic: str = "AND"
    short_logic: str = "AND"
    order_type: str = "market"
    sl_mode: str = "atr_multiple"
    sl_value: float = 1.5
    tp_mode: str = "rr_multiple"
    tp_value: float = 2.5
    risk_mode: str = "percent"
    risk_value: float = 1.0
    breakeven_r: float | None = None
    trailing_mode: str = "none"
    trailing_value: float = 0.0
    partial_close_r: float | None = None
    partial_close_pct: float = 0.0
    save_to_db: bool = True


class PythonValidateRequest(BaseModel):
    name: str = "Custom Python Strategy"
    symbol: str = "XAUUSD"
    timeframe: str = "m15"
    code: str
    save_to_db: bool = False


class BacktestRunRequest(BaseModel):
    symbol: str = "XAUUSD"
    timeframe: str = "h1"
    preset_key: str = "xauusd_ict_sweep_fvg"
    strategy_id: str | None = None
    start_utc: str | None = None
    end_utc: str | None = None
    initial_balance: float = 10000.0
    broker_profile: str | None = None
    spread_pips: float | None = None
    commission_per_lot: float | None = None
    slippage_pips: float = 0.0
    use_ltf_resolution: bool = True
    breakeven_r: float | None = None
    trailing_mode: str = "none"
    trailing_value: float = 0.0
    partial_close_r: float | None = None
    partial_close_pct: float = 0.0
    max_bars: int = 3000


class CalculatorRequest(BaseModel):
    symbol: str = "XAUUSD"
    direction: str = "long"
    account_equity: float = 10000.0
    account_currency: str = "USD"
    risk_mode: str = "percent"
    risk_value: float = 1.0
    entry_price: float = 2650.0
    stop_loss: float = 2642.0
    take_profit: float = 2670.0
    spread_pips: float = 2.0
    commission_per_lot: float = 7.0
    leverage: int = 100


class CorrelationRequest(BaseModel):
    symbols: list[str] = Field(default_factory=lambda: ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY"])
    timeframe: str = "d1"
    positions: list[dict[str, Any]] = Field(default_factory=list)


class PropFirmRequest(BaseModel):
    backtest_id: str
    profile_name: str = "FTMO 2-Step ($100k)"
    custom_starting_balance: float | None = None
    custom_profit_target_pct: float | None = None
    custom_daily_dd_pct: float | None = None
    custom_max_overall_dd_pct: float | None = None


class OptimizationRequest(BaseModel):
    symbol: str = "XAUUSD"
    timeframe: str = "h1"
    preset_key: str = "xauusd_ict_sweep_fvg"
    sl_values: list[float] = Field(default_factory=lambda: [1.0, 1.5, 2.0])
    tp_values: list[float] = Field(default_factory=lambda: [2.0, 2.5, 3.0])
    mode: str = "grid"
    initial_balance: float = 10000.0
    max_bars: int = 1500
    run_walk_forward: bool = True


class AIAnalystRequest(BaseModel):
    backtest_id: str
    user_question: str = ""


class DataSyncRequest(BaseModel):
    symbol: str = "XAUUSD"
    timeframe: str = "h1"
    start_date: str = "2024-01-01"
    end_date: str = "2024-06-01"


# ---------------------------------------------------------------------------
# Public Health & Authentication Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {"status": "ok", "app": APP_NAME, "version": APP_VERSION}


@app.post("/api/auth/login")
def api_login(body: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
    ok, err = authenticate_credentials(request, body.user_id, body.password)
    if not ok:
        raise HTTPException(status_code=401, detail=err)
    uid = os.environ.get("APP_USER_ID", "Pankaj Kushwah").strip()
    token = create_session_token(uid)
    set_session_cookie(response, request, token)
    return {"authenticated": True, "user_id": uid}


@app.post("/api/auth/logout")
def api_logout(request: Request, response: Response) -> dict[str, Any]:
    clear_session_cookie(response, request)
    return {"authenticated": False}


@app.get("/api/auth/me")
def api_me(user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    return {"authenticated": True, "user_id": user["uid"], "exp": user["exp"]}


# ---------------------------------------------------------------------------
# Protected Dashboard Endpoints (All require valid HttpOnly cookie)
# ---------------------------------------------------------------------------


@app.get("/api/overview")
def api_overview(_user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    db, data_mgr, storage_info = get_runtime_db_and_data_mgr()
    datasets = data_mgr.list_datasets()
    backtests = db.list_backtests()
    strategies = db.list_strategies()
    counts = db.get_table_counts()
    return _json_safe(
        {
            "app": APP_NAME,
            "version": APP_VERSION,
            "theme": THEME,
            "storage": storage_info,
            "counts": counts,
            "datasets_count": len(datasets),
            "backtests_count": len(backtests),
            "strategies_count": len(strategies),
            "recent_backtests": backtests[:8],
            "supported_instruments": list(SUPPORTED_INSTRUMENTS),
            "supported_timeframes": list(SUPPORTED_TIMEFRAMES),
        }
    )


@app.get("/api/instruments")
def api_instruments(_user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    specs = {sym: _REGISTRY.get(sym).to_dict() for sym in _REGISTRY.list_symbols()}
    return _json_safe({"specs": specs, "broker_profiles": _REGISTRY.list_broker_profiles()})


@app.get("/api/datasets")
def api_list_datasets(_user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    _, data_mgr, storage_info = get_runtime_db_and_data_mgr()
    return _json_safe({"datasets": data_mgr.list_datasets(), "storage": storage_info})


@app.post("/api/datasets/sync")
def api_sync_dataset(body: DataSyncRequest, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    from src.data.data_loader import DukascopyFetcher

    db, data_mgr, _ = get_runtime_db_and_data_mgr()
    fetcher = DukascopyFetcher()
    try:
        csv_path = fetcher.fetch_to_csv(
            symbol=body.symbol.upper(),
            timeframe=body.timeframe.lower(),
            start_utc=body.start_date,
            end_utc=body.end_date,
            out_dir=data_mgr.raw_dir,
        )
        summary = data_mgr.ingest_csv(csv_path, symbol=body.symbol.upper(), timeframe=body.timeframe.lower())
        return _json_safe({"status": "synced", "dataset": summary})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Data sync failed: {exc}") from exc


@app.get("/api/candles")
def api_candles(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("h1"),
    start_utc: str | None = Query(None),
    end_utc: str | None = Query(None),
    limit: int = Query(500, ge=20, le=2000),
    backtest_id: str | None = Query(None),
    trade_index: int = Query(0, ge=0),
    _user: dict[str, Any] = Depends(require_auth),
) -> dict[str, Any]:
    db, data_mgr, _ = get_runtime_db_and_data_mgr()
    trade_obj: dict[str, Any] | None = None
    warmup_bars = 0

    if backtest_id:
        trades = db.get_backtest_trades(backtest_id)
        if not trades:
            raise HTTPException(status_code=404, detail="No closed trades found for this backtest.")
        t_idx = min(trade_index, len(trades) - 1)
        trade_obj = trades[t_idx]
        import pandas as pd

        tf_mins = TIMEFRAME_MINUTES.get(timeframe.lower(), 60)
        ent_ts = pd.Timestamp(trade_obj["entry_time_utc"])
        ex_ts = pd.Timestamp(trade_obj["exit_time_utc"])
        s_ts = ent_ts - pd.Timedelta(minutes=tf_mins * 60)
        e_ts = ex_ts + pd.Timedelta(minutes=tf_mins * 30)
        lookback = max(pd.Timedelta(minutes=tf_mins * 140), pd.Timedelta(days=4))
        df_all = data_mgr.load_candles(symbol.upper(), timeframe.lower(), start_utc=(s_ts - lookback).isoformat(), end_utc=e_ts.isoformat())
        if df_all.empty:
            raise HTTPException(status_code=404, detail="No historical candles found for trade window.")
        ts_col = pd.to_datetime(df_all["timestamp"], utc=True)
        s_utc = s_ts.tz_localize("UTC") if s_ts.tzinfo is None else s_ts.tz_convert("UTC")
        pre_df = df_all[ts_col < s_utc].tail(85)
        win_df = df_all[ts_col >= s_utc].tail(limit)
        df = pd.concat([pre_df, win_df], ignore_index=True)
        warmup_bars = len(pre_df)
    else:
        df = data_mgr.load_candles(symbol.upper(), timeframe.lower(), start_utc=start_utc, end_utc=end_utc)
        if df.empty:
            raise HTTPException(status_code=404, detail="No historical candles found for the requested dataset/range.")
        if len(df) > limit:
            df = df.tail(limit).reset_index(drop=True)

    spec = _REGISTRY.get(symbol.upper())
    payload = prepare_tv_replay_payload(
        df_candles=df,
        trade=trade_obj,
        price_decimals=spec.price_decimals,
        warmup_bars=warmup_bars,
    )
    payload["symbol"] = symbol.upper()
    payload["timeframe"] = timeframe.upper()
    return _json_safe(payload)


@app.get("/api/strategies")
def api_strategies(_user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    db, _, _ = get_runtime_db_and_data_mgr()
    presets = {k: v.to_dict() for k, v in get_builtin_presets().items()}
    return _json_safe({"saved": db.list_strategies(), "presets": presets})


@app.post("/api/strategies/ai-interpret")
def api_ai_interpret(body: NLStrategyRequest, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    draft = interpret_natural_language_strategy(
        description=body.description,
        clarifications=body.clarifications,
        default_symbol=body.default_symbol.upper(),
    )
    return _json_safe(
        {
            "strategy_spec": draft.candidate_spec.to_dict(),
            "explanation": draft.summary,
            "detected_elements": draft.detected_elements,
            "ambiguities": draft.missing_or_ambiguous,
            "clarification_questions": draft.clarification_questions,
            "used_ai": draft.used_llm,
            "warnings": draft.warnings,
        }
    )


@app.post("/api/strategies/screenshot")
async def api_screenshot_strategy(
    file: UploadFile = File(...),
    annotations: str = Form(""),
    default_symbol: str = Form("XAUUSD"),
    _user: dict[str, Any] = Depends(require_auth),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw or len(raw) > 4_000_000:
        raise HTTPException(status_code=400, detail="Screenshot must be non-empty and under 4 MB.")
    res = analyze_chart_screenshot(
        image_bytes=raw,
        image_mime=file.content_type or "image/png",
        user_annotations=annotations,
        default_symbol=default_symbol.upper(),
    )
    return _json_safe(
        {
            "strategy_spec": res.candidate_spec.to_dict(),
            "visual_observations": res.visual_observations,
            "detected_elements": res.identified_levels_and_patterns,
            "clarification_questions": res.clarification_questions,
            "used_ai": res.used_llm,
            "warnings": res.warnings,
        }
    )


@app.post("/api/strategies/visual")
def api_visual_strategy(body: VisualStrategyRequest, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    spec = build_visual_strategy_spec(
        name=body.name,
        symbol=body.symbol.upper(),
        timeframe=body.timeframe.lower(),
        long_rules=body.long_rules,
        short_rules=body.short_rules,
        long_logic=body.long_logic,
        short_logic=body.short_logic,
        order_type=body.order_type,
        sl_mode=body.sl_mode,
        sl_value=body.sl_value,
        tp_mode=body.tp_mode,
        tp_value=body.tp_value,
        risk_mode=body.risk_mode,
        risk_value=body.risk_value,
        breakeven_r=body.breakeven_r,
        trailing_mode=body.trailing_mode,
        trailing_value=body.trailing_value,
        partial_close_r=body.partial_close_r,
        partial_close_pct=body.partial_close_pct,
    )
    if body.save_to_db:
        db, _, _ = get_runtime_db_and_data_mgr()
        db.save_strategy(spec.to_dict(), status="approved")
    return _json_safe({"strategy_spec": spec.to_dict(), "human_explanation": explain_strategy_human(spec)})


@app.post("/api/strategies/python-validate")
def api_python_validate(body: PythonValidateRequest, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    val = validate_python_strategy_ast(body.code)
    if not val.is_valid:
        return _json_safe({"is_valid": False, "errors": val.errors, "warnings": val.warnings})
    spec = StrategySpec(
        strategy_id=f"py_{body.name.lower().replace(' ', '_')}",
        name=body.name,
        creation_method="python_editor",
        symbol=body.symbol.upper(),
        timeframe=body.timeframe.lower(),
        strategy_type="python",
        python_code=body.code,
    )
    if body.save_to_db:
        db, _, _ = get_runtime_db_and_data_mgr()
        db.save_strategy(spec.to_dict(), status="approved")
    return _json_safe({"is_valid": True, "errors": [], "warnings": val.warnings, "strategy_spec": spec.to_dict()})


@app.post("/api/backtests/run")
def api_run_backtest(body: BacktestRunRequest, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    db, data_mgr, _ = get_runtime_db_and_data_mgr()
    sym = body.symbol.upper()
    tf = body.timeframe.lower()
    df = data_mgr.load_candles(sym, tf, start_utc=body.start_utc, end_utc=body.end_utc)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No historical candles found for {sym} {tf.upper()}.")
    if len(df) > body.max_bars:
        df = df.tail(body.max_bars).reset_index(drop=True)

    if body.strategy_id:
        strat_dict = db.load_strategy_spec_dict(body.strategy_id)
        if strat_dict is None:
            raise HTTPException(status_code=404, detail="Selected strategy not found.")
        strat = StrategySpec.from_dict(strat_dict)
    else:
        presets = get_builtin_presets(symbol=sym, timeframe=tf)
        strat = presets.get(body.preset_key) or next(iter(presets.values()))

    strat.symbol = sym
    strat.timeframe = tf
    strat.trade_management.breakeven_r = body.breakeven_r
    strat.trade_management.trailing_mode = body.trailing_mode
    strat.trade_management.trailing_value = body.trailing_value
    strat.trade_management.partial_close_r = body.partial_close_r
    strat.trade_management.partial_close_pct = body.partial_close_pct

    ltf_df = None
    if body.use_ltf_resolution and tf != "m1":
        start_iso = df["timestamp"].iloc[0].isoformat()
        end_iso = df["timestamp"].iloc[-1].isoformat()
        cand_ltf = data_mgr.load_candles(sym, "m5" if tf in ("h1", "h4", "d1") else "m1", start_utc=start_iso, end_utc=end_iso)
        if not cand_ltf.empty:
            ltf_df = cand_ltf

    exec_cfg = ExecutionConfig(
        spread_pips=body.spread_pips,
        commission_per_lot=body.commission_per_lot,
        slippage_pips=body.slippage_pips,
        use_ltf_resolution=body.use_ltf_resolution,
    )
    engine = BacktestEngine(registry=_REGISTRY)
    result = engine.run(
        df=df,
        strategy=strat,
        initial_balance=body.initial_balance,
        broker_profile=body.broker_profile,
        execution_config=exec_cfg,
        ltf_df=ltf_df,
    )
    db.save_backtest_result(result)
    eq_records = result.equity_curve.tail(250).to_dict(orient="records") if not result.equity_curve.empty else []
    return _json_safe(
        {
            "backtest_id": result.backtest_id,
            "summary": result.analytics.to_summary_dict(),
            "trades_count": len(result.trades),
            "trades": [t.to_dict() for t in result.trades[:200]],
            "equity_curve": eq_records,
        }
    )


@app.get("/api/backtests")
def api_list_backtests(_user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    db, _, _ = get_runtime_db_and_data_mgr()
    return _json_safe({"backtests": db.list_backtests()})


@app.get("/api/backtests/{backtest_id}/trades")
def api_backtest_trades(backtest_id: str, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    db, _, _ = get_runtime_db_and_data_mgr()
    trades = db.get_backtest_trades(backtest_id)
    return _json_safe({"backtest_id": backtest_id, "trades": trades})


@app.post("/api/calculators/run")
def api_calculators(body: CalculatorRequest, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    spec = _REGISTRY.get(body.symbol.upper())
    sizing = calculate_position_size(
        spec=spec,
        account_equity=body.account_equity,
        entry_price=body.entry_price,
        stop_loss=body.stop_loss,
        risk_mode=body.risk_mode,
        risk_value=body.risk_value,
        leverage=body.leverage,
        account_currency=body.account_currency,
    )
    spread_cost = calculate_spread_cost(spec, body.spread_pips, sizing.lots, price=body.entry_price, account_currency=body.account_currency)
    commission = calculate_commission(body.commission_per_lot, sizing.lots)
    pnl_tp = calculate_pnl(
        spec=spec,
        direction=body.direction,
        entry_price=body.entry_price,
        exit_price=body.take_profit,
        lots=sizing.lots,
        commission=commission,
        initial_risk=sizing.risk_amount,
        account_currency=body.account_currency,
    )
    sl_pips = calculate_pip_distance(spec, body.entry_price, body.stop_loss)
    tp_pips = calculate_pip_distance(spec, body.entry_price, body.take_profit)
    rr_ratio = round(tp_pips / sl_pips, 2) if sl_pips > 0 else 0.0
    required_margin = spec.required_margin(sizing.lots, body.entry_price, body.leverage)
    return _json_safe(
        {
            "sizing": sizing,
            "sl_pips": round(sl_pips, 2),
            "tp_pips": round(tp_pips, 2),
            "rr_ratio": rr_ratio,
            "spread_cost_usd": round(spread_cost, 2),
            "commission_usd": round(commission, 2),
            "projected_tp_pnl": pnl_tp,
            "required_margin": round(required_margin, 2),
        }
    )


@app.post("/api/correlation/analyze")
def api_correlation(body: CorrelationRequest, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    _, data_mgr, _ = get_runtime_db_and_data_mgr()
    corr_report = compute_returns_correlation(data_mgr, symbols=[s.upper() for s in body.symbols], timeframe=body.timeframe.lower())
    exposure = analyze_portfolio_usd_exposure(body.positions, _REGISTRY, corr_matrix=corr_report.correlation_matrix)
    matrix_dict = corr_report.correlation_matrix.round(3).to_dict() if not corr_report.correlation_matrix.empty else {}
    return _json_safe({"matrix": matrix_dict, "warnings": corr_report.warnings, "usd_exposure": exposure})


@app.post("/api/prop-firm/simulate")
def api_prop_firm(body: PropFirmRequest, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    db, _, _ = get_runtime_db_and_data_mgr()
    trades = db.get_backtest_trades(body.backtest_id)
    if not trades:
        raise HTTPException(status_code=404, detail="No trades found for selected backtest.")
    profiles = get_default_prop_profiles()
    rules = profiles.get(body.profile_name, next(iter(profiles.values())))
    if body.custom_starting_balance or body.custom_profit_target_pct or body.custom_daily_dd_pct or body.custom_max_overall_dd_pct:
        rules = PropFirmRules(
            name=body.profile_name,
            starting_balance=body.custom_starting_balance or rules.starting_balance,
            profit_target_pct=body.custom_profit_target_pct or rules.profit_target_pct,
            daily_dd_pct=body.custom_daily_dd_pct or rules.daily_dd_pct,
            max_overall_dd_pct=body.custom_max_overall_dd_pct or rules.max_overall_dd_pct,
        )
    sim = simulate_prop_firm_challenge(trades, rules)
    return _json_safe({"rules": rules.to_dict(), "simulation": sim})


@app.post("/api/optimization/run")
def api_optimization(body: OptimizationRequest, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    _, data_mgr, _ = get_runtime_db_and_data_mgr()
    sym = body.symbol.upper()
    tf = body.timeframe.lower()
    df = data_mgr.load_candles(sym, tf)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No candles found for {sym} {tf.upper()}.")
    if len(df) > body.max_bars:
        df = df.tail(body.max_bars).reset_index(drop=True)
    presets = get_builtin_presets(symbol=sym, timeframe=tf)
    strat = presets.get(body.preset_key) or next(iter(presets.values()))
    report = run_parameter_search(
        df=df,
        base_strategy=strat,
        sl_values=body.sl_values[:5],
        tp_values=body.tp_values[:5],
        mode=body.mode,
        initial_balance=body.initial_balance,
        registry=_REGISTRY,
    )
    folds = []
    wf_notes = []
    if body.run_walk_forward and len(df) >= 240:
        folds, wf_notes = run_walk_forward_analysis(
            df=df,
            base_strategy=strat,
            sl_values=body.sl_values[:3],
            tp_values=body.tp_values[:3],
            n_folds=3,
            initial_balance=body.initial_balance,
            registry=_REGISTRY,
        )
    return _json_safe({"report": report, "walk_forward_folds": folds, "walk_forward_notes": wf_notes})


@app.post("/api/ai-analyst/analyze")
def api_ai_analyst(body: AIAnalystRequest, _user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    db, _, _ = get_runtime_db_and_data_mgr()
    runs = db.list_backtests()
    run_row = next((r for r in runs if r["backtest_id"] == body.backtest_id), None)
    if run_row is None:
        raise HTTPException(status_code=404, detail="Backtest run not found.")
    trades = db.get_backtest_trades(body.backtest_id)
    report = analyze_backtest_with_ai(run_row=run_row, trades=trades, comparison_runs=runs[:5], user_question=body.user_question)
    return _json_safe(report)


@app.get("/api/reports/{backtest_id}/{fmt}")
def api_export_report(backtest_id: str, fmt: str, _user: dict[str, Any] = Depends(require_auth)) -> Response:
    db, _, _ = get_runtime_db_and_data_mgr()
    runs = db.list_backtests()
    run_row = next((r for r in runs if r["backtest_id"] == backtest_id), None)
    if run_row is None:
        raise HTTPException(status_code=404, detail="Backtest not found.")
    trades = db.get_backtest_trades(backtest_id)
    fmt_l = fmt.lower()
    if fmt_l == "csv":
        data = export_trades_csv_bytes(trades)
        return StreamingResponse(iter([data]), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{backtest_id}_trades.csv"'})
    if fmt_l == "xlsx":
        data = export_backtest_excel_bytes(run_row, trades)
        return StreamingResponse(
            iter([data]),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{backtest_id}_report.xlsx"'},
        )
    if fmt_l == "pdf":
        data = export_backtest_pdf_bytes(run_row, trades)
        return StreamingResponse(iter([data]), media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{backtest_id}_report.pdf"'})
    raise HTTPException(status_code=400, detail="Unsupported report format. Use csv, xlsx, or pdf.")
