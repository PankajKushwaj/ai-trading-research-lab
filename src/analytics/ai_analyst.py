from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence

import pandas as pd

from src.core.ai_provider import GeminiProvider


@dataclass
class AnalystReport:
    """Structured diagnostic separating measured backtest facts from AI hypotheses."""

    measured_facts: dict[str, Any]
    deterministic_findings: list[str]
    ai_narrative: str
    used_llm: bool
    hypotheses_disclaimer: str = (
        "Measured statistics reflect historical backtest data under explicit execution assumptions. "
        "Any diagnostic hypotheses or robustness suggestions are exploratory and NEVER guarantee future profitability."
    )


ANALYST_SYSTEM_PROMPT = """You are a senior quantitative trading analyst.
Review the trader's measured backtest statistics and multi-strategy comparison.
You MUST:
1. Clearly separate MEASURED RESULTS (exact numbers provided) from HYPOTHESES / SUGGESTIONS.
2. Identify strategy strengths, weaknesses, losing-trade drivers, best/worst sessions, drawdown risks, R:R behavior, and potential overfitting signals.
3. Recommend concrete robustness tests (walk-forward, Monte Carlo, spread stress, regime filtering).
4. NEVER fabricate metrics not present in the input and NEVER guarantee future profitability."""


def extract_measured_diagnostics(run_row: dict[str, Any], trades: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact verifiable facts from a saved backtest and its trade history."""
    metrics = json.loads(run_row["metrics_json"])
    assumptions = json.loads(run_row["execution_assumptions_json"])
    df_t = pd.DataFrame(trades) if trades else pd.DataFrame()

    session_stats: list[dict[str, Any]] = []
    dir_stats: list[dict[str, Any]] = []
    loss_summary: dict[str, Any] = {}

    if not df_t.empty:
        for sess, grp in df_t.groupby(df_t["session_name"].fillna("Unknown")):
            session_stats.append(
                {
                    "session": str(sess),
                    "trades": int(len(grp)),
                    "win_rate_pct": round(float((grp["net_pnl_usd"] > 0).mean() * 100.0), 2),
                    "net_pnl_usd": round(float(grp["net_pnl_usd"].sum()), 2),
                }
            )
        for d, grp in df_t.groupby("direction"):
            dir_stats.append(
                {
                    "direction": str(d),
                    "trades": int(len(grp)),
                    "win_rate_pct": round(float((grp["net_pnl_usd"] > 0).mean() * 100.0), 2),
                    "net_pnl_usd": round(float(grp["net_pnl_usd"].sum()), 2),
                }
            )
        losers = df_t[df_t["net_pnl_usd"] < 0]
        if not losers.empty:
            loss_summary = {
                "losing_trades_count": int(len(losers)),
                "worst_loss_usd": round(float(losers["net_pnl_usd"].min()), 2),
                "avg_loss_usd": round(float(losers["net_pnl_usd"].mean()), 2),
                "top_losing_exit_reason": str(losers["exit_reason"].mode().iloc[0]) if "exit_reason" in losers else "N/A",
                "total_costs_on_losers_usd": round(float(losers["trading_costs_usd"].sum()), 2),
            }

    return {
        "backtest_id": run_row["backtest_id"],
        "symbol": run_row["symbol"],
        "timeframe": run_row["timeframe"],
        "period": f"{run_row['dataset_start_utc'][:10]} to {run_row['dataset_end_utc'][:10]}",
        "metrics": metrics,
        "execution_assumptions": {
            "spread_pips": assumptions.get("spread_pips"),
            "commission_per_lot": assumptions.get("commission_per_lot"),
            "ambiguous_bar_policy": assumptions.get("ambiguous_bar_policy"),
            "ltf_timeframe": assumptions.get("ltf_timeframe"),
        },
        "session_breakdown": sorted(session_stats, key=lambda x: x["net_pnl_usd"], reverse=True),
        "direction_breakdown": dir_stats,
        "losing_trade_analysis": loss_summary,
    }


def analyze_backtest_with_ai(
    run_row: dict[str, Any],
    trades: Sequence[dict[str, Any]],
    comparison_runs: Sequence[dict[str, Any]] | None = None,
    user_question: str = "",
    provider: GeminiProvider | None = None,
) -> AnalystReport:
    """Generate quantitative diagnostic report combining exact facts and Gemini commentary."""
    facts = extract_measured_diagnostics(run_row, trades)
    m = facts["metrics"]

    findings: list[str] = []
    total_tr = int(m.get("total_trades", 0))
    pf = m.get("profit_factor")
    dd_pct = float(m.get("max_drawdown_pct", 0.0))
    costs = float(m.get("total_trading_costs_usd", 0.0))
    gross_p = float(m.get("gross_profit_usd", 0.0))

    if total_tr < 30:
        findings.append(f"Sample size flag (measured): Only {total_tr} trades recorded (< 30); statistical significance is low.")
    if pf is not None and pf < 1.0:
        findings.append(f"Negative edge (measured): Profit factor is {pf:.2f} (< 1.00) under modeled spread/commission.")
    elif pf is not None and pf > 3.0 and total_tr < 50:
        findings.append(f"Potential overfitting signal (hypothesis): High PF ({pf:.2f}) on small sample ({total_tr} trades).")
    if dd_pct > 15.0:
        findings.append(f"Drawdown warning (measured): Max drawdown reached {dd_pct:.2f}%, which would breach typical 10% prop limits.")
    if gross_p > 0 and costs > 0.35 * gross_p:
        findings.append(f"Cost drag (measured): Trading costs (${costs:,.2f}) consumed {costs / gross_p * 100:.1f}% of gross profit.")
    if facts["session_breakdown"]:
        best_s = facts["session_breakdown"][0]
        worst_s = facts["session_breakdown"][-1]
        findings.append(
            f"Session dispersion (measured): Best = {best_s['session']} (${best_s['net_pnl_usd']:+,.2f}, WR {best_s['win_rate_pct']}%), "
            f"Worst = {worst_s['session']} (${worst_s['net_pnl_usd']:+,.2f}, WR {worst_s['win_rate_pct']}%)."
        )

    comp_payload = []
    for cr in comparison_runs or []:
        if cr["backtest_id"] != run_row["backtest_id"]:
            comp_payload.append(
                {
                    "backtest_id": cr["backtest_id"],
                    "symbol": cr["symbol"],
                    "timeframe": cr["timeframe"],
                    "metrics": json.loads(cr["metrics_json"]),
                }
            )

    prov = provider or GeminiProvider()
    if not prov.is_configured():
        narrative = (
            "Gemini API key not configured (`GEMINI_API_KEY`). Displaying deterministic measured diagnostics only.\n\n"
            + "\n".join(f"- {f}" for f in findings)
        )
        return AnalystReport(
            measured_facts=facts,
            deterministic_findings=findings,
            ai_narrative=narrative,
            used_llm=False,
        )

    prompt_data = {"primary_backtest": facts, "comparison_backtests": comp_payload, "deterministic_flags": findings}
    prompt = f"Backtest diagnostic payload:\n{json.dumps(prompt_data, indent=2)}"
    if user_question.strip():
        prompt += f"\n\nSpecific user question:\n{user_question.strip()}"

    ai_text = prov.generate_text(prompt=prompt, system_instruction=ANALYST_SYSTEM_PROMPT, temperature=0.2)
    return AnalystReport(
        measured_facts=facts,
        deterministic_findings=findings,
        ai_narrative=ai_text,
        used_llm=True,
    )
