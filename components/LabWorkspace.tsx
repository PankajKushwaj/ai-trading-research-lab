"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Bot,
  Calculator,
  CandlestickChart,
  Code2,
  Database,
  FileSpreadsheet,
  GitBranch,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  Play,
  ShieldAlert,
  Sliders,
  Trophy,
  X,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import TradingViewReplay, { ReplayCandle, ReplayTrade } from "@/components/TradingViewReplay";

const MODULES = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "ai_lab", label: "AI Strategy Lab", icon: Bot },
  { id: "visual_builder", label: "Visual Strategy Builder", icon: GitBranch },
  { id: "python_editor", label: "Python Strategy Editor", icon: Code2 },
  { id: "data_manager", label: "Historical Data Manager", icon: Database },
  { id: "backtesting", label: "Backtesting Workspace", icon: Play },
  { id: "chart_replay", label: "Chart Replay", icon: CandlestickChart },
  { id: "trade_history", label: "Trade History", icon: History },
  { id: "calculators", label: "Trading Calculators", icon: Calculator },
  { id: "risk_management", label: "Risk Management", icon: ShieldAlert },
  { id: "correlation", label: "Correlation Dashboard", icon: Activity },
  { id: "prop_firm", label: "Prop Firm Simulator", icon: Trophy },
  { id: "optimization", label: "Strategy Optimization", icon: Sliders },
  { id: "ai_analyst", label: "AI Analyst", icon: BarChart3 },
  { id: "reports", label: "Reports and Settings", icon: FileSpreadsheet },
] as const;

type ModuleId = (typeof MODULES)[number]["id"];

interface LabWorkspaceProps {
  userId: string;
  onLogout: () => void;
}

export default function LabWorkspace({ userId, onLogout }: LabWorkspaceProps) {
  const [active, setActive] = useState<ModuleId>("overview");
  const [mobileMenu, setMobileMenu] = useState(false);
  const [overview, setOverview] = useState<any>(null);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [backtests, setBacktests] = useState<any[]>([]);
  const [strategies, setStrategies] = useState<any>({ saved: [], presets: {} });
  const [instruments, setInstruments] = useState<any>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  // Module states
  const [nlDesc, setNlDesc] = useState("Buy XAUUSD M15 during London-NY overlap after sweep of PDL and bullish FVG with 1.5 ATR stop and 2.5R TP");
  const [nlResult, setNlResult] = useState<any>(null);
  const [shotFile, setShotFile] = useState<File | null>(null);
  const [shotNotes, setShotNotes] = useState("");
  const [shotResult, setShotResult] = useState<any>(null);

  const [visName, setVisName] = useState("Custom Visual SMC");
  const [visSym, setVisSym] = useState("XAUUSD");
  const [visTf, setVisTf] = useState("h1");
  const [visSl, setVisSl] = useState(1.5);
  const [visTp, setVisTp] = useState(2.5);
  const [visResult, setVisResult] = useState<any>(null);

  const [pyName, setPyName] = useState("EMA Cross Causal");
  const [pyCode, setPyCode] = useState(
    "def on_bar(ctx):\n    if ctx.get('close') > ctx.get('sma_20', ctx.get('close')):\n        ctx.buy(sl_atr=1.5, tp_rr=2.0)\n"
  );
  const [pyResult, setPyResult] = useState<any>(null);

  const [syncSym, setSyncSym] = useState("XAUUSD");
  const [syncTf, setSyncTf] = useState("h1");
  const [syncStart, setSyncStart] = useState("2024-01-01");
  const [syncEnd, setSyncEnd] = useState("2024-06-01");

  const [btSym, setBtSym] = useState("XAUUSD");
  const [btTf, setBtTf] = useState("h1");
  const [btPreset, setBtPreset] = useState("xauusd_ict_sweep_fvg");
  const [btBalance, setBtBalance] = useState(10000);
  const [btSlippage, setBtSlippage] = useState(0);
  const [btBeR, setBtBeR] = useState<string>("");
  const [btTrailMode, setBtTrailMode] = useState("none");
  const [btPartialR, setBtPartialR] = useState<string>("");
  const [btResult, setBtResult] = useState<any>(null);

  const [replayMode, setReplayMode] = useState<"free" | "trade">("free");
  const [repSym, setRepSym] = useState("XAUUSD");
  const [repTf, setRepTf] = useState("h1");
  const [repBtId, setRepBtId] = useState("");
  const [repTradeIdx, setRepTradeIdx] = useState(0);
  const [repPayload, setRepPayload] = useState<{
    candles: ReplayCandle[];
    trade: ReplayTrade | null;
    decimals: number;
    symbol: string;
    timeframe: string;
  } | null>(null);
  const [repSma, setRepSma] = useState(true);
  const [repSmc, setRepSmc] = useState(true);
  const [repSess, setRepSess] = useState(true);
  const [repPd, setRepPd] = useState(true);

  const [histBtId, setHistBtId] = useState("");
  const [histTrades, setHistTrades] = useState<any[]>([]);

  const [calcSym, setCalcSym] = useState("XAUUSD");
  const [calcDir, setCalcDir] = useState("long");
  const [calcEq, setCalcEq] = useState(10000);
  const [calcRiskPct, setCalcRiskPct] = useState(1.0);
  const [calcEntry, setCalcEntry] = useState(2650);
  const [calcSl, setCalcSl] = useState(2642);
  const [calcTp, setCalcTp] = useState(2670);
  const [calcRes, setCalcRes] = useState<any>(null);

  const [corrRes, setCorrRes] = useState<any>(null);
  const [propBtId, setPropBtId] = useState("");
  const [propProfile, setPropProfile] = useState("FTMO 2-Step ($100k)");
  const [propRes, setPropRes] = useState<any>(null);

  const [optSym, setOptSym] = useState("XAUUSD");
  const [optTf, setOptTf] = useState("h1");
  const [optRes, setOptRes] = useState<any>(null);

  const [aiBtId, setAiBtId] = useState("");
  const [aiQuestion, setAiQuestion] = useState("Identify main drawdown drivers and session edge.");
  const [aiRes, setAiRes] = useState<any>(null);

  const [busy, setBusy] = useState(false);

  async function refreshAll() {
    try {
      const [ov, ds, bt, st, inst] = await Promise.all([
        apiFetch<any>("/api/overview"),
        apiFetch<any>("/api/datasets"),
        apiFetch<any>("/api/backtests"),
        apiFetch<any>("/api/strategies"),
        apiFetch<any>("/api/instruments"),
      ]);
      setOverview(ov);
      setDatasets(ds.datasets || []);
      setBacktests(bt.backtests || []);
      setStrategies(st);
      setInstruments(inst);
      if ((bt.backtests || []).length > 0) {
        const firstId = bt.backtests[0].backtest_id;
        setRepBtId((p) => p || firstId);
        setHistBtId((p) => p || firstId);
        setPropBtId((p) => p || firstId);
        setAiBtId((p) => p || firstId);
      }
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Failed to load dashboard data");
    }
  }

  useEffect(() => {
    refreshAll();
  }, []);

  async function runAction(fn: () => Promise<void>) {
    setErrMsg(null);
    setStatusMsg(null);
    setBusy(true);
    try {
      await fn();
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : "Operation failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleLogout() {
    await apiFetch("/api/auth/logout", { method: "POST" });
    onLogout();
  }

  async function loadReplayCandles() {
    await runAction(async () => {
      const q =
        replayMode === "trade" && repBtId
          ? `/api/candles?symbol=${repSym}&timeframe=${repTf}&backtest_id=${encodeURIComponent(repBtId)}&trade_index=${repTradeIdx}&limit=2000`
          : `/api/candles?symbol=${repSym}&timeframe=${repTf}&limit=2000`;
      const data = await apiFetch<any>(q);
      setRepPayload(data);
    });
  }

  return (
    <div className="min-h-screen flex bg-[#1E2028] text-white">
      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 bg-[#23252E] border-r border-[#454753] flex flex-col transition-transform lg:static lg:translate-x-0 ${
          mobileMenu ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="p-4 border-b border-[#454753] flex items-center justify-between">
          <div>
            <div className="font-bold text-sm text-white">AI Trading Research Lab</div>
            <div className="text-xs font-semibold text-[#D8125B]">Forex &amp; Gold Terminal</div>
          </div>
          <button type="button" onClick={() => setMobileMenu(false)} className="lg:hidden text-[#B8BAC6]">
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto p-2 space-y-0.5">
          {MODULES.map((m) => {
            const Icon = m.icon;
            const isActive = active === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  setActive(m.id);
                  setMobileMenu(false);
                }}
                className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                  isActive
                    ? "bg-[#D8125B] text-white"
                    : "text-[#B8BAC6] hover:bg-[#2C2E39] hover:text-white"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span className="truncate">{m.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-3 border-t border-[#454753] space-y-2">
          <div className="text-[11px] text-[#B8BAC6]">
            Signed in as <span className="text-white font-semibold">{userId}</span>
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="w-full flex items-center justify-center gap-2 rounded-lg border border-[#454753] bg-[#2C2E39] hover:bg-[#454753] py-2 text-xs font-semibold text-white cursor-pointer"
          >
            <LogOut className="h-3.5 w-3.5" />
            Sign Out
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 border-b border-[#454753] bg-[#2C2E39] px-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <button type="button" onClick={() => setMobileMenu(true)} className="lg:hidden text-white">
              <Menu className="h-5 w-5" />
            </button>
            <h1 className="text-base font-bold">
              {MODULES.find((m) => m.id === active)?.label}
            </h1>
          </div>
          <div className="text-xs text-[#B8BAC6]">
            {overview?.storage?.environment === "vercel_serverless"
              ? "Vercel Serverless Mode"
              : "Local Research Server"}
          </div>
        </header>

        <main className="flex-1 p-4 md:p-6 overflow-y-auto space-y-4">
          {errMsg && (
            <div className="rounded-lg border border-[#EF4444]/60 bg-[#EF4444]/15 px-4 py-2.5 text-xs text-red-200">
              {errMsg}
            </div>
          )}
          {statusMsg && (
            <div className="rounded-lg border border-[#16A34A]/60 bg-[#16A34A]/15 px-4 py-2.5 text-xs text-green-200">
              {statusMsg}
            </div>
          )}

          {active === "overview" && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4">
                  <div className="text-xs text-[#B8BAC6]">Historical Datasets</div>
                  <div className="text-2xl font-bold mt-1">{overview?.datasets_count ?? 0}</div>
                </div>
                <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4">
                  <div className="text-xs text-[#B8BAC6]">Saved Strategies</div>
                  <div className="text-2xl font-bold mt-1">{overview?.strategies_count ?? 0}</div>
                </div>
                <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4">
                  <div className="text-xs text-[#B8BAC6]">Backtest Runs</div>
                  <div className="text-2xl font-bold mt-1">{overview?.backtests_count ?? 0}</div>
                </div>
                <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4">
                  <div className="text-xs text-[#B8BAC6]">Instruments</div>
                  <div className="text-2xl font-bold mt-1">
                    {overview?.supported_instruments?.length ?? 8}
                  </div>
                </div>
              </div>

              {overview?.storage?.note && (
                <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 text-xs text-[#B8BAC6]">
                  <span className="font-semibold text-white">Storage Mode: </span>
                  {overview.storage.note}
                </div>
              )}

              <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4">
                <h2 className="text-sm font-semibold mb-3">Recent Backtests</h2>
                {backtests.length === 0 ? (
                  <p className="text-xs text-[#B8BAC6]">No saved backtests yet. Run one in Backtesting Workspace.</p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left">
                      <thead className="text-[#B8BAC6] border-b border-[#454753]">
                        <tr>
                          <th className="py-2 pr-3">ID</th>
                          <th className="py-2 pr-3">Symbol</th>
                          <th className="py-2 pr-3">TF</th>
                          <th className="py-2 pr-3">Strategy</th>
                          <th className="py-2 pr-3">Net P&amp;L</th>
                        </tr>
                      </thead>
                      <tbody>
                        {backtests.slice(0, 8).map((r) => (
                          <tr key={r.backtest_id} className="border-b border-[#454753]/50">
                            <td className="py-2 pr-3 font-mono">{r.backtest_id}</td>
                            <td className="py-2 pr-3">{r.symbol}</td>
                            <td className="py-2 pr-3 uppercase">{r.timeframe}</td>
                            <td className="py-2 pr-3">{r.strategy_id}</td>
                            <td className={`py-2 pr-3 font-semibold ${(r.net_profit_usd ?? 0) >= 0 ? "text-[#16A34A]" : "text-[#EF4444]"}`}>
                              ${Number(r.net_profit_usd ?? 0).toFixed(2)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}

          {active === "ai_lab" && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
                <h2 className="text-sm font-semibold">Natural Language Strategy Interpreter</h2>
                <textarea
                  rows={4}
                  value={nlDesc}
                  onChange={(e) => setNlDesc(e.target.value)}
                  className="w-full rounded-lg border border-[#454753] bg-[#1E2028] p-2.5 text-xs text-white"
                />
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    runAction(async () => {
                      const res = await apiFetch<any>("/api/strategies/ai-interpret", {
                        method: "POST",
                        body: JSON.stringify({ description: nlDesc, default_symbol: "XAUUSD" }),
                      });
                      setNlResult(res);
                    })
                  }
                  className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer"
                >
                  Interpret Strategy
                </button>
                {nlResult && (
                  <pre className="max-h-64 overflow-auto rounded bg-[#1E2028] p-3 text-[11px] text-[#B8BAC6]">
                    {JSON.stringify(nlResult, null, 2)}
                  </pre>
                )}
              </div>

              <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
                <h2 className="text-sm font-semibold">Chart Screenshot Strategy Analyzer</h2>
                <input
                  type="file"
                  accept="image/*"
                  onChange={(e) => setShotFile(e.target.files?.[0] || null)}
                  className="text-xs text-[#B8BAC6]"
                />
                <input
                  type="text"
                  value={shotNotes}
                  onChange={(e) => setShotNotes(e.target.value)}
                  placeholder="Optional annotations (e.g. Bullish OB + FVG)"
                  className="w-full rounded-lg border border-[#454753] bg-[#1E2028] p-2 text-xs text-white"
                />
                <button
                  type="button"
                  disabled={busy || !shotFile}
                  onClick={() =>
                    runAction(async () => {
                      if (!shotFile) return;
                      const fd = new FormData();
                      fd.append("file", shotFile);
                      fd.append("annotations", shotNotes);
                      fd.append("default_symbol", "XAUUSD");
                      const res = await apiFetch<any>("/api/strategies/screenshot", {
                        method: "POST",
                        body: fd,
                      });
                      setShotResult(res);
                    })
                  }
                  className="rounded-lg bg-[#D8125B] disabled:opacity-50 px-4 py-2 text-xs font-semibold text-white cursor-pointer"
                >
                  Analyze Screenshot
                </button>
                {shotResult && (
                  <pre className="max-h-64 overflow-auto rounded bg-[#1E2028] p-3 text-[11px] text-[#B8BAC6]">
                    {JSON.stringify(shotResult, null, 2)}
                  </pre>
                )}
              </div>
            </div>
          )}

          {active === "visual_builder" && (
            <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
              <h2 className="text-sm font-semibold">Visual Strategy Builder</h2>
              <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
                <input value={visName} onChange={(e) => setVisName(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="Strategy Name" />
                <select value={visSym} onChange={(e) => setVisSym(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  {(overview?.supported_instruments || ["XAUUSD", "EURUSD"]).map((s: string) => <option key={s} value={s}>{s}</option>)}
                </select>
                <select value={visTf} onChange={(e) => setVisTf(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  {(overview?.supported_timeframes || ["m15", "h1", "d1"]).map((t: string) => <option key={t} value={t}>{t.toUpperCase()}</option>)}
                </select>
                <input type="number" step="0.1" value={visSl} onChange={(e) => setVisSl(Number(e.target.value))} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="SL ATR" />
                <input type="number" step="0.1" value={visTp} onChange={(e) => setVisTp(Number(e.target.value))} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="TP RR" />
              </div>
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  runAction(async () => {
                    const res = await apiFetch<any>("/api/strategies/visual", {
                      method: "POST",
                      body: JSON.stringify({
                        name: visName,
                        symbol: visSym,
                        timeframe: visTf,
                        sl_value: visSl,
                        tp_value: visTp,
                        long_rules: [{ left: "close", op: ">", right: "ema_20" }],
                        short_rules: [{ left: "close", op: "<", right: "ema_20" }],
                        save_to_db: true,
                      }),
                    });
                    setVisResult(res);
                    setStatusMsg("Visual strategy built and saved.");
                    refreshAll();
                  })
                }
                className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer"
              >
                Build &amp; Save Strategy
              </button>
              {visResult && (
                <div className="rounded bg-[#1E2028] p-3 text-xs text-[#B8BAC6] whitespace-pre-wrap">
                  {visResult.human_explanation}
                </div>
              )}
            </div>
          )}

          {active === "python_editor" && (
            <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
              <h2 className="text-sm font-semibold">RestrictedPython Strategy Editor</h2>
              <input value={pyName} onChange={(e) => setPyName(e.target.value)} className="w-full md:w-72 rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" />
              <textarea rows={8} value={pyCode} onChange={(e) => setPyCode(e.target.value)} className="w-full rounded border border-[#454753] bg-[#1E2028] p-3 font-mono text-xs text-white" />
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    runAction(async () => {
                      const res = await apiFetch<any>("/api/strategies/python-validate", {
                        method: "POST",
                        body: JSON.stringify({ name: pyName, code: pyCode, save_to_db: true }),
                      });
                      setPyResult(res);
                      if (res.is_valid) {
                        setStatusMsg("Python strategy validated AST & saved.");
                        refreshAll();
                      }
                    })
                  }
                  className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer"
                >
                  Validate AST &amp; Save
                </button>
              </div>
              {pyResult && (
                <pre className="rounded bg-[#1E2028] p-3 text-[11px] text-[#B8BAC6]">
                  {JSON.stringify(pyResult, null, 2)}
                </pre>
              )}
            </div>
          )}

          {active === "data_manager" && (
            <div className="space-y-4">
              <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
                <h2 className="text-sm font-semibold">Fetch Historical Data (Dukascopy)</h2>
                <div className="grid grid-cols-2 md:grid-cols-5 gap-2">
                  <select value={syncSym} onChange={(e) => setSyncSym(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                    {(overview?.supported_instruments || ["XAUUSD", "EURUSD"]).map((s: string) => <option key={s} value={s}>{s}</option>)}
                  </select>
                  <select value={syncTf} onChange={(e) => setSyncTf(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                    {(overview?.supported_timeframes || ["m15", "h1", "d1"]).map((t: string) => <option key={t} value={t}>{t.toUpperCase()}</option>)}
                  </select>
                  <input type="date" value={syncStart} onChange={(e) => setSyncStart(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" />
                  <input type="date" value={syncEnd} onChange={(e) => setSyncEnd(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" />
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      runAction(async () => {
                        await apiFetch("/api/datasets/sync", {
                          method: "POST",
                          body: JSON.stringify({ symbol: syncSym, timeframe: syncTf, start_date: syncStart, end_date: syncEnd }),
                        });
                        setStatusMsg(`Synced ${syncSym} ${syncTf.toUpperCase()} candles.`);
                        refreshAll();
                      })
                    }
                    className="rounded-lg bg-[#D8125B] px-3 py-2 text-xs font-semibold text-white cursor-pointer"
                  >
                    Sync Candles
                  </button>
                </div>
              </div>

              <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 overflow-x-auto">
                <h2 className="text-sm font-semibold mb-3">Available Cleaned Datasets ({datasets.length})</h2>
                <table className="w-full text-xs text-left">
                  <thead className="text-[#B8BAC6] border-b border-[#454753]">
                    <tr>
                      <th className="py-2 pr-3">Symbol</th>
                      <th className="py-2 pr-3">TF</th>
                      <th className="py-2 pr-3">Rows</th>
                      <th className="py-2 pr-3">Start UTC</th>
                      <th className="py-2 pr-3">End UTC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {datasets.map((d, i) => (
                      <tr key={i} className="border-b border-[#454753]/50">
                        <td className="py-1.5 pr-3 font-semibold">{d.symbol}</td>
                        <td className="py-1.5 pr-3 uppercase">{d.timeframe}</td>
                        <td className="py-1.5 pr-3">{Number(d.row_count || 0).toLocaleString()}</td>
                        <td className="py-1.5 pr-3 font-mono">{String(d.start_utc || "").slice(0, 10)}</td>
                        <td className="py-1.5 pr-3 font-mono">{String(d.end_utc || "").slice(0, 10)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {active === "backtesting" && (
            <div className="space-y-4">
              <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
                <h2 className="text-sm font-semibold">Backtest Configuration (Spread, Commission, Slippage, BE/Trailing/Partial)</h2>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <select value={btSym} onChange={(e) => setBtSym(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                    {(overview?.supported_instruments || ["XAUUSD", "EURUSD"]).map((s: string) => <option key={s} value={s}>{s}</option>)}
                  </select>
                  <select value={btTf} onChange={(e) => setBtTf(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                    {(overview?.supported_timeframes || ["m15", "h1", "d1"]).map((t: string) => <option key={t} value={t}>{t.toUpperCase()}</option>)}
                  </select>
                  <select value={btPreset} onChange={(e) => setBtPreset(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                    {Object.keys(strategies.presets || { xauusd_ict_sweep_fvg: {} }).map((k) => (
                      <option key={k} value={k}>{k}</option>
                    ))}
                  </select>
                  <input type="number" value={btBalance} onChange={(e) => setBtBalance(Number(e.target.value))} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="Initial Balance" />
                  <input type="number" step="0.1" value={btSlippage} onChange={(e) => setBtSlippage(Number(e.target.value))} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="Slippage pips" />
                  <input value={btBeR} onChange={(e) => setBtBeR(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="Breakeven R (opt)" />
                  <select value={btTrailMode} onChange={(e) => setBtTrailMode(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                    <option value="none">Trailing: None</option>
                    <option value="atr">Trailing: ATR</option>
                    <option value="structure">Trailing: Structure</option>
                  </select>
                  <input value={btPartialR} onChange={(e) => setBtPartialR(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="Partial Close R (opt)" />
                </div>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    runAction(async () => {
                      const res = await apiFetch<any>("/api/backtests/run", {
                        method: "POST",
                        body: JSON.stringify({
                          symbol: btSym,
                          timeframe: btTf,
                          preset_key: btPreset,
                          initial_balance: btBalance,
                          slippage_pips: btSlippage,
                          breakeven_r: btBeR ? Number(btBeR) : null,
                          trailing_mode: btTrailMode,
                          partial_close_r: btPartialR ? Number(btPartialR) : null,
                          partial_close_pct: btPartialR ? 0.5 : 0.0,
                        }),
                      });
                      setBtResult(res);
                      setStatusMsg(`Backtest ${res.backtest_id} finished (${res.trades_count} trades).`);
                      refreshAll();
                    })
                  }
                  className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer"
                >
                  Run Backtest
                </button>
              </div>

              {btResult && (
                <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
                  <div className="text-sm font-semibold">Backtest Result — {btResult.backtest_id}</div>
                  <pre className="rounded bg-[#1E2028] p-3 text-xs text-[#B8BAC6] overflow-auto">
                    {JSON.stringify(btResult.summary, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          )}

          {active === "chart_replay" && (
            <div className="space-y-3">
              <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 flex flex-wrap items-center gap-3">
                <select value={replayMode} onChange={(e) => setReplayMode(e.target.value as "free" | "trade")} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  <option value="free">Free Market Chart Replay</option>
                  <option value="trade">Saved Backtest Trade Replay</option>
                </select>
                <select value={repSym} onChange={(e) => setRepSym(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  {(overview?.supported_instruments || ["XAUUSD", "EURUSD"]).map((s: string) => <option key={s} value={s}>{s}</option>)}
                </select>
                <select value={repTf} onChange={(e) => setRepTf(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  {(overview?.supported_timeframes || ["m15", "h1", "d1"]).map((t: string) => <option key={t} value={t}>{t.toUpperCase()}</option>)}
                </select>
                {replayMode === "trade" && (
                  <>
                    <select value={repBtId} onChange={(e) => setRepBtId(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                      {backtests.map((b) => <option key={b.backtest_id} value={b.backtest_id}>{b.backtest_id}</option>)}
                    </select>
                    <input type="number" min={0} value={repTradeIdx} onChange={(e) => setRepTradeIdx(Number(e.target.value))} className="w-20 rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" />
                  </>
                )}
                <button type="button" disabled={busy} onClick={loadReplayCandles} className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer">
                  Load Chart
                </button>
              </div>

              <div className="flex flex-wrap gap-4 text-xs text-[#B8BAC6] px-1">
                <label className="flex items-center gap-1.5"><input type="checkbox" checked={repSma} onChange={(e) => setRepSma(e.target.checked)} /> SMA 20 &amp; SMA 80</label>
                <label className="flex items-center gap-1.5"><input type="checkbox" checked={repSmc} onChange={(e) => setRepSmc(e.target.checked)} /> SMC</label>
                <label className="flex items-center gap-1.5"><input type="checkbox" checked={repSess} onChange={(e) => setRepSess(e.target.checked)} /> Sessions</label>
                <label className="flex items-center gap-1.5"><input type="checkbox" checked={repPd} onChange={(e) => setRepPd(e.target.checked)} /> PDH / PDL</label>
              </div>

              {repPayload && (
                <TradingViewReplay
                  candles={repPayload.candles}
                  trade={repPayload.trade}
                  symbol={repPayload.symbol}
                  timeframe={repPayload.timeframe}
                  decimals={repPayload.decimals}
                  showSma={repSma}
                  showSmc={repSmc}
                  showSessions={repSess}
                  showPdhPdl={repPd}
                />
              )}
            </div>
          )}

          {active === "trade_history" && (
            <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
              <div className="flex flex-wrap gap-2 items-center">
                <select value={histBtId} onChange={(e) => setHistBtId(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  {backtests.map((b) => <option key={b.backtest_id} value={b.backtest_id}>{b.backtest_id} ({b.symbol})</option>)}
                </select>
                <button
                  type="button"
                  disabled={!histBtId || busy}
                  onClick={() =>
                    runAction(async () => {
                      const res = await apiFetch<any>(`/api/backtests/${encodeURIComponent(histBtId)}/trades`);
                      setHistTrades(res.trades || []);
                    })
                  }
                  className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer"
                >
                  Load Trades
                </button>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-[#B8BAC6] border-b border-[#454753]">
                    <tr>
                      <th className="py-2 pr-3">Dir</th>
                      <th className="py-2 pr-3">Entry Time</th>
                      <th className="py-2 pr-3">Entry</th>
                      <th className="py-2 pr-3">Exit</th>
                      <th className="py-2 pr-3">Net P&amp;L</th>
                    </tr>
                  </thead>
                  <tbody>
                    {histTrades.map((t, i) => (
                      <tr key={i} className="border-b border-[#454753]/50">
                        <td className="py-1.5 pr-3 uppercase">{t.direction}</td>
                        <td className="py-1.5 pr-3 font-mono">{String(t.entry_time_utc).slice(0, 16)}</td>
                        <td className="py-1.5 pr-3">{t.entry_price}</td>
                        <td className="py-1.5 pr-3">{t.exit_price}</td>
                        <td className={`py-1.5 pr-3 font-semibold ${t.net_pnl_usd >= 0 ? "text-[#16A34A]" : "text-[#EF4444]"}`}>
                          ${Number(t.net_pnl_usd).toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {active === "calculators" && (
            <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
              <h2 className="text-sm font-semibold">Position Size, Pip, Margin, Spread &amp; R:R Calculator</h2>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <select value={calcSym} onChange={(e) => setCalcSym(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  {(overview?.supported_instruments || ["XAUUSD", "EURUSD"]).map((s: string) => <option key={s} value={s}>{s}</option>)}
                </select>
                <select value={calcDir} onChange={(e) => setCalcDir(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  <option value="long">Long</option>
                  <option value="short">Short</option>
                </select>
                <input type="number" value={calcEq} onChange={(e) => setCalcEq(Number(e.target.value))} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="Equity $" />
                <input type="number" step="0.1" value={calcRiskPct} onChange={(e) => setCalcRiskPct(Number(e.target.value))} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="Risk %" />
                <input type="number" step="0.01" value={calcEntry} onChange={(e) => setCalcEntry(Number(e.target.value))} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="Entry" />
                <input type="number" step="0.01" value={calcSl} onChange={(e) => setCalcSl(Number(e.target.value))} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="Stop Loss" />
                <input type="number" step="0.01" value={calcTp} onChange={(e) => setCalcTp(Number(e.target.value))} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" placeholder="Take Profit" />
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    runAction(async () => {
                      const res = await apiFetch<any>("/api/calculators/run", {
                        method: "POST",
                        body: JSON.stringify({
                          symbol: calcSym,
                          direction: calcDir,
                          account_equity: calcEq,
                          risk_value: calcRiskPct,
                          entry_price: calcEntry,
                          stop_loss: calcSl,
                          take_profit: calcTp,
                        }),
                      });
                      setCalcRes(res);
                    })
                  }
                  className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer"
                >
                  Calculate
                </button>
              </div>
              {calcRes && (
                <pre className="rounded bg-[#1E2028] p-3 text-xs text-[#B8BAC6] overflow-auto">
                  {JSON.stringify(calcRes, null, 2)}
                </pre>
              )}
            </div>
          )}

          {active === "risk_management" && (
            <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
              <h2 className="text-sm font-semibold">Instrument Specifications &amp; Margin Rules</h2>
              <pre className="max-h-96 overflow-auto rounded bg-[#1E2028] p-3 text-xs text-[#B8BAC6]">
                {JSON.stringify(instruments, null, 2)}
              </pre>
            </div>
          )}

          {active === "correlation" && (
            <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  runAction(async () => {
                    const res = await apiFetch<any>("/api/correlation/analyze", {
                      method: "POST",
                      body: JSON.stringify({
                        symbols: ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY"],
                        timeframe: "d1",
                        positions: [{ symbol: "XAUUSD", direction: "long", lots: 0.2 }],
                      }),
                    });
                    setCorrRes(res);
                  })
                }
                className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer"
              >
                Compute Returns Correlation &amp; USD Exposure
              </button>
              {corrRes && (
                <pre className="rounded bg-[#1E2028] p-3 text-xs text-[#B8BAC6] overflow-auto">
                  {JSON.stringify(corrRes, null, 2)}
                </pre>
              )}
            </div>
          )}

          {active === "prop_firm" && (
            <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
              <div className="flex flex-wrap gap-2">
                <select value={propBtId} onChange={(e) => setPropBtId(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  {backtests.map((b) => <option key={b.backtest_id} value={b.backtest_id}>{b.backtest_id}</option>)}
                </select>
                <input value={propProfile} onChange={(e) => setPropProfile(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" />
                <button
                  type="button"
                  disabled={!propBtId || busy}
                  onClick={() =>
                    runAction(async () => {
                      const res = await apiFetch<any>("/api/prop-firm/simulate", {
                        method: "POST",
                        body: JSON.stringify({ backtest_id: propBtId, profile_name: propProfile }),
                      });
                      setPropRes(res);
                    })
                  }
                  className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer"
                >
                  Simulate Challenge
                </button>
              </div>
              {propRes && (
                <pre className="rounded bg-[#1E2028] p-3 text-xs text-[#B8BAC6] overflow-auto">
                  {JSON.stringify(propRes, null, 2)}
                </pre>
              )}
            </div>
          )}

          {active === "optimization" && (
            <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
              <div className="flex flex-wrap gap-2">
                <select value={optSym} onChange={(e) => setOptSym(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  {(overview?.supported_instruments || ["XAUUSD", "EURUSD"]).map((s: string) => <option key={s} value={s}>{s}</option>)}
                </select>
                <select value={optTf} onChange={(e) => setOptTf(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  {(overview?.supported_timeframes || ["h1", "d1"]).map((t: string) => <option key={t} value={t}>{t.toUpperCase()}</option>)}
                </select>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    runAction(async () => {
                      const res = await apiFetch<any>("/api/optimization/run", {
                        method: "POST",
                        body: JSON.stringify({ symbol: optSym, timeframe: optTf }),
                      });
                      setOptRes(res);
                    })
                  }
                  className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer"
                >
                  Run Grid Search &amp; Walk-Forward
                </button>
              </div>
              {optRes && (
                <pre className="max-h-96 overflow-auto rounded bg-[#1E2028] p-3 text-xs text-[#B8BAC6]">
                  {JSON.stringify(optRes, null, 2)}
                </pre>
              )}
            </div>
          )}

          {active === "ai_analyst" && (
            <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-3">
              <div className="flex flex-wrap gap-2">
                <select value={aiBtId} onChange={(e) => setAiBtId(e.target.value)} className="rounded border border-[#454753] bg-[#1E2028] p-2 text-xs">
                  {backtests.map((b) => <option key={b.backtest_id} value={b.backtest_id}>{b.backtest_id}</option>)}
                </select>
                <input value={aiQuestion} onChange={(e) => setAiQuestion(e.target.value)} className="flex-1 min-w-[220px] rounded border border-[#454753] bg-[#1E2028] p-2 text-xs" />
                <button
                  type="button"
                  disabled={!aiBtId || busy}
                  onClick={() =>
                    runAction(async () => {
                      const res = await apiFetch<any>("/api/ai-analyst/analyze", {
                        method: "POST",
                        body: JSON.stringify({ backtest_id: aiBtId, user_question: aiQuestion }),
                      });
                      setAiRes(res);
                    })
                  }
                  className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white cursor-pointer"
                >
                  Analyze Backtest
                </button>
              </div>
              {aiRes && (
                <pre className="max-h-96 overflow-auto rounded bg-[#1E2028] p-3 text-xs text-[#B8BAC6]">
                  {JSON.stringify(aiRes, null, 2)}
                </pre>
              )}
            </div>
          )}

          {active === "reports" && (
            <div className="rounded-lg border border-[#454753] bg-[#2C2E39] p-4 space-y-4">
              <h2 className="text-sm font-semibold">Export Protected Reports (CSV / Excel / PDF)</h2>
              {backtests.length === 0 ? (
                <p className="text-xs text-[#B8BAC6]">Run a backtest first to export reports.</p>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {(["csv", "xlsx", "pdf"] as const).map((fmt) => (
                    <a
                      key={fmt}
                      href={`/api/reports/${encodeURIComponent(backtests[0].backtest_id)}/${fmt}`}
                      className="rounded-lg bg-[#D8125B] px-4 py-2 text-xs font-semibold text-white"
                    >
                      Download {fmt.toUpperCase()} ({backtests[0].backtest_id})
                    </a>
                  ))}
                </div>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
