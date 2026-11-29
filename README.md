# AI Trading Research Lab (v1.0.0)

Personal quantitative Forex and Gold (`XAUUSD`, `EURUSD`, `GBPUSD`, `USDJPY`, `USDCHF`, `USDCAD`, `AUDUSD`, `NZDUSD`) research workstation built for Windows 10/11 and Python 3.14 (64-bit).

---

## Quick Start

1. **Launch the Dashboard**
   Double-click [run_dashboard.bat](file:///E:/trade%20back/run_dashboard.bat) or run from PowerShell:
   ```powershell
   cd "E:\trade back"
   & "E:\trade back\.venv\Scripts\python.exe" -m streamlit run app.py --browser.gatherUsageStats false
   ```
2. **Optional Gemini AI Key (Never Hardcoded)**
   Copy [.env.example](file:///E:/trade%20back/.env.example) to `.env` and set `GEMINI_API_KEY=...` for full Gemini AI natural-language strategy interpretation, TradingView screenshot analysis, and post-backtest AI Analyst commentary. Without a key, deterministic offline parsers/diagnostics remain active.
3. **Run Full Test Suite**
   ```powershell
   cd "E:\trade back"
   & "E:\trade back\.venv\Scripts\python.exe" -m pytest -v
   ```
4. **Backup & Restore**
   ```powershell
   & "E:\trade back\.venv\Scripts\python.exe" scripts\backup_and_restore.py backup
   & "E:\trade back\.venv\Scripts\python.exe" scripts\backup_and_restore.py restore --archive backups\<file>.zip
   ```

---

## Key Architecture & Accuracy Guarantees

- **Read-Only Legacy Preservation**: `D:\desktop\BACKTESTING\duka\data` and `D:\desktop\GoldBacktest` are strictly read-only. Cleaned Parquet datasets (`data_store\cleaned\`) and SQLite persistence (`data_store\research.db`) live inside `E:\trade back\`.
- **BID-Only Data Disclosure**: Dukascopy CSVs provide BID-side OHLC only. Ask prices are modeled explicitly via configurable spread (`Ask = Bid + Spread`) unless a `BID_ASK` CSV is imported.
- **Zero Look-Ahead Bias**:
  - Higher-timeframe alignment (`synchronize_higher_timeframe`) exposes HTF candles strictly at `htf_open + duration`.
  - Causal swing highs/lows, `BOS`/`CHOCH`, `FVG`, `Order Blocks`, and `PDH`/`PDL` (`ny_close` 17:00 ET DST-aware rollover) never access future bars.
  - Signals emitted on bar `i` close execute on bar `i + 1 + delay` or later.
  - Ambiguous bars touching both SL and TP use `M1` LTF chronological tie-breaking when available, otherwise documented `conservative_sl_first`.
- **Restricted Python Sandbox**: Custom Python strategies pass static AST security validation + `RestrictedPython` compilation + `CausalBarContext` (blocks `import`, filesystem/OS calls, dunders, and negative `bars_ago`).
- **15 Dashboard Modules**: Overview, AI Strategy Lab, Visual Strategy Builder, Python Strategy Editor, Historical Data Manager, Backtesting Workspace, Chart Replay, Trade History, Trading Calculators (66 calculators across 6 categories), Risk Management, Correlation Dashboard, Prop Firm Simulator, Strategy Optimization, AI Analyst, and Reports & Settings.
