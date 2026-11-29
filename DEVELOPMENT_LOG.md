# AI Trading Research Lab — Development Log

## Phase 1: Project & Dataset Inspection (Completed)
- Inspected existing scripts in `D:\desktop\GoldBacktest` (`check_quality.py`, `inspect_data.py`, `prepare_pdh_pdl.py`, `pdh_pdl_levels.csv`) and historical datasets in `D:\desktop\BACKTESTING\duka\data`.
- Audited all 7 `XAUUSD` CSVs (`m1`, `m5`, `m15`, `m30`, `h1`, `h4`, `d1`, 2016-10-19 to 2026-10-19, ~4.66M candles): 0 NaNs, 0 duplicate timestamps, 0 out-of-order rows, 0 invalid OHLC bars, 0 negative/zero volume rows.
- Identified BID-only data caveat, UTC midnight Sunday partial daily candles, and expected rollover/weekend gaps.
- Verified PyPI wheels for all core & transitive packages on Python 3.14 (64-bit Windows).

## Phase 2: Foundation (Completed)
- Installed **Python 3.14.10 (64-bit)** and created isolated `E:\trade back\.venv`.
- Kept `D:\desktop\BACKTESTING\duka\data` and `D:\desktop\GoldBacktest` strictly read-only.
- Implemented foundation modules:
  - `config/settings.py`, `config/instruments.json` (8 priority instruments, 3 configurable broker profiles)
  - `src/core/instrument_specs.py` (pip/point/tick value, quote/account currency conversion, lot normalization, margin)
  - `src/core/database_manager.py` (`data_store/research.db` SQLite schema)
  - `src/data/data_validator.py`, `src/data/data_loader.py`, `src/data/timeframe_manager.py`, `src/data/data_manager.py`
  - `app.py`, `src/ui/theme.py`, `src/ui/pages/overview.py`, `src/ui/pages/data_manager_page.py`, `.streamlit/config.toml`, `run_dashboard.bat`
- Downloaded and validated maximum available Dukascopy history (`D1`, `H1`, `M15`, `M5`) for `EURUSD`, `GBPUSD`, `USDJPY`, `USDCHF`, `USDCAD`, `AUDUSD`, `NZDUSD` (35 total datasets indexed across 8 instruments; 0 invalid rows, 0 duplicate timestamps, 0 invalid OHLC bars).
- Verified 18/18 unit & UI smoke tests (`pytest -v`) and live Streamlit HTTP `/_stcore/health` check (`200 ok`).

## Phase 3: Backtesting Engine (Completed)
- Built shared financial calculation & risk layer: `src/core/calculator_engine.py`, `src/core/risk_manager.py`.
- Built causal technical & SMC indicators + unified `StrategySpec` schema: `src/strategy/schema.py`, `src/strategy/indicators.py`, `src/strategy/strategy_engine.py` (supports declarative rules and 3 built-in presets: PDH/PDL Sweep + BOS, EMA 20/50 Cross, RSI Mean Reversion).
- Built event-driven candle-by-candle execution & backtesting engine: `src/engine/execution_engine.py`, `src/engine/backtest_engine.py` (zero look-ahead, market/limit/stop orders, Bid/Ask spread + commission + slippage + execution delay, M1 LTF ambiguous bar resolution + conservative SL-first fallback, break-even, trailing stop, partial close, reproducibility manifest).
- Built performance analytics & SQLite backtest/trade persistence: `src/analytics/analytics.py`, `src/core/database_manager.py`.
- Built interactive Streamlit pages: `src/ui/pages/backtesting_workspace.py`, `src/ui/pages/trade_history_page.py`, `src/ui/pages/risk_management_page.py`.
- Verified 26/26 automated tests (`pytest -v`) including manual-math trade verification, LTF tie-breaking, partial close/BE, and UI smoke checks across all active pages.

## Phase 4: Complete Trading Calculator Suite (Completed)
- Implemented all 66 financial calculators across 6 modular engines in `src/core/calculators/`:
  - `trade_planning.py` (12): R:R, Position Size, Lot Size, Pip Value, Pip Distance, P&L, SL Solver, TP Solver, True Break-Even, Trailing Stop, Partial Profit, Average Entry Price.
  - `risk_calcs.py` (12): Risk %, Monetary Risk, Daily Loss, Max Drawdown, Recovery After DD, Consecutive Loss Impact & Markov Streak Probability, Analytical Risk of Ruin, Compounding, Max Open Exposure, Portfolio Risk, Correlation-Adjusted Exposure (`sqrt(r^T C r)`), Optimal Risk / Kelly Comparison.
  - `prop_firm_calcs.py` (12): Daily DD, Overall DD, Static vs Trailing DD, Remaining Loss Allowance, Profit Target, Required Daily Profit, Consistency Rule, Challenge Progress, Payout, Profit Split, Max Lot Size Under Prop Rules.
  - `performance_calcs.py` (12): Win Rate, Avg R:R, Trade Expectancy, Profit Factor, Required Win Rate, Sharpe, Sortino, Recovery Factor, Max Consecutive Wins/Losses, CAGR, Equity Growth.
  - `market_calcs.py` (12): Forex Pip, XAUUSD Point & Tick, Spread Cost, Commission, Swap, Margin, Effective Leverage, Currency Conversion, ATR Stop Loss, Historical Volatility, DST-Aware Session Time Converter, All-In Trading Cost.
  - `advanced_calcs.py` (6): Monte Carlo Simulator, Risk of Ruin Target-vs-Ruin Simulation, Position Sizing Comparison, Portfolio Correlation Matrix (live D1 data), Trade Expectancy Simulation, Strategy Probability Analysis.
- Built interactive `src/ui/pages/trading_calculators_page.py` with broker/contract overrides, multi-currency support, transparent formulas & step-by-step outputs, and Plotly Monte Carlo curves.
- Verified with expanded `tests/test_calculators_suite.py` and UI smoke checks.

## Phase 5: Three Strategy Creation Methods (Completed)
- Upgraded `src/strategy/indicators.py` with strictly causal Order Blocks, Support/Resistance zones, active FVG tracking, and swing liquidity sweeps.
- Upgraded `src/strategy/strategy_engine.py`, `src/engine/backtest_engine.py`, and `src/core/database_manager.py` for zero-look-ahead multi-timeframe synchronization, `python_callable` execution, and SQLite strategy versioning (`strategies` + `strategy_versions`).
- Implemented Method B (`src/strategy/visual_builder.py`, `src/ui/pages/visual_strategy_builder_page.py`) with AND/OR rule groups, MTF conditions, and plain-English strategy summaries.
- Implemented Method C (`src/strategy/python_runner.py`, `src/ui/pages/python_strategy_editor_page.py`) using AST static security validation + `RestrictedPython` sandbox + `CausalBarContext` (blocks imports, file/OS access, dunders, and negative `bars_ago` future candle access).
- Implemented Method A (`src/core/ai_provider.py`, `src/strategy/strategy_interpreter.py`, `src/strategy/screenshot_analyzer.py`, `src/ui/pages/ai_strategy_lab_page.py`) with configurable Gemini API provider (`GEMINI_API_KEY` env/local `.env` only), deterministic fallback, clarification questions, and mandatory approval gate.
- Verified with `tests/test_strategy_creation.py` and full UI smoke tests.

## Phase 6: Charting, Analytics & Correlation (Completed)
- Built `src/analytics/chart_visualizer.py` and `src/ui/pages/chart_replay_page.py`: interactive Plotly candlesticks, trade entry/exit/SL/TP overlays, toggleable causal SMC overlays (BOS, CHOCH, FVG, Order Blocks, S/R, Sweeps, PDH/PDL, session bands), timeframe switching, prev/next trade navigation, bar-by-bar Candle Replay cursor, and exact displayed candle inspection.
- Enhanced `src/ui/pages/backtesting_workspace.py` with Monthly Return Heatmap, Win/Loss P&L Distribution, R-Multiple Distribution, and Trade Duration vs P&L charts.
- Built `src/analytics/correlation_engine.py`, `src/engine/portfolio_manager.py`, and `src/ui/pages/correlation_dashboard_page.py`: real historical correlation matrices across all 8 priority pairs, 20d/50d/100d rolling correlations, directional USD exposure decomposition with correlated-position warnings, and Multi-Instrument Portfolio Backtesting.
- Verified with `tests/test_phase6_charts_and_correlation.py` and UI smoke checks.

## Phase 7: Advanced Features (Completed)
- Built `src/analytics/prop_firm_simulator.py` and `src/ui/pages/prop_firm_simulator_page.py` with saved prop profiles in `research.db`, static/trailing DD, daily DD, consistency rule, weekend/news restrictions, rule violation logs, and PDF export.
- Built `src/analytics/optimization_engine.py` and `src/ui/pages/strategy_optimization_page.py` with Grid/Random search, risk-adjusted robustness scoring, rolling IS/OOS Walk-Forward analysis, volatility regime breakdown, Monte Carlo bootstrap, and overfitting warnings.
- Built `src/analytics/ai_analyst.py` and `src/ui/pages/ai_analyst_page.py` with Gemini API diagnostics separating measured facts from hypotheses and multi-strategy comparison.
- Built `src/analytics/report_generator.py` and `src/ui/pages/reports_settings_page.py` with CSV, multi-sheet Excel (`.xlsx`), ReportLab PDF, JSON manifest exports, backtest version comparison, and SQLite DB backup.
- Wired all 15 main navigation pages into `app.py` and verified with `tests/test_phase7_advanced.py` and `tests/test_ui_smoke.py`.

## Phase 8: Final Testing, Optimization & Backup/Recovery (Completed)
- Profiled `XAUUSD M1` slice load (`281,901` rows in `0.10s`) and `H1` + `M1` LTF tie-breaker backtest (`13.02s`, `17.9 MB` peak Python memory).
- Added `@st.cache_resource` registry caching in `app.py`, `.env.example`, `.gitignore`, and bumped `APP_VERSION = "1.0.0"`.
- Built `scripts/backup_and_restore.py` using SQLite online `.backup()` API + config/strategy ZIP archiving, and wired into `Reports and Settings`.
- Updated `README.md` with complete setup, testing, and backup/recovery documentation.
- Verified full regression suite (`tests/test_phase8_reproducibility_and_backup.py` + all Phase 2–7 tests), live Streamlit HTTP endpoints (`/_stcore/health` & `/`), and read-only legacy folder integrity.
