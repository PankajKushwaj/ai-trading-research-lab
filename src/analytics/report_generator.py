from __future__ import annotations

import io
import json
from typing import Any, Sequence

import openpyxl
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.analytics.prop_firm_simulator import PropFirmSimulationResult


def export_trades_csv_bytes(trades: Sequence[dict[str, Any]]) -> bytes:
    """Export trade history as UTF-8 CSV bytes."""
    df = pd.DataFrame(trades)
    return df.to_csv(index=False).encode("utf-8")


def export_backtest_excel_bytes(
    run_row: dict[str, Any],
    trades: Sequence[dict[str, Any]],
) -> bytes:
    """Export complete multi-sheet Excel research workbook (.xlsx)."""
    wb = openpyxl.Workbook()
    metrics = json.loads(run_row["metrics_json"])
    assumptions = json.loads(run_row["execution_assumptions_json"])

    # Sheet 1: Summary
    ws_sum = wb.active
    ws_sum.title = "Summary"
    ws_sum.append(["AI Trading Research Lab — Backtest Report"])
    ws_sum.append(["Backtest ID", run_row["backtest_id"]])
    ws_sum.append(["Instrument", run_row["symbol"]])
    ws_sum.append(["Timeframe", run_row["timeframe"].upper()])
    ws_sum.append(["Dataset", run_row["dataset_id"]])
    ws_sum.append(["Period (UTC)", f"{run_row['dataset_start_utc'][:19]} -> {run_row['dataset_end_utc'][:19]}"])
    ws_sum.append(["Strategy", f"{run_row['strategy_id']} (v{run_row['strategy_version']})"])
    ws_sum.append(["Software Version", run_row["software_version"]])
    ws_sum.append([])
    ws_sum.append(["Performance Metric", "Value"])
    for k, v in metrics.items():
        ws_sum.append([k, v if v is not None else "N/A"])

    # Sheet 2: Trades
    ws_tr = wb.create_sheet("Trades")
    df_t = pd.DataFrame(trades)
    if not df_t.empty:
        ws_tr.append(df_t.columns.tolist())
        for row in df_t.itertuples(index=False, name=None):
            ws_tr.append(list(row))

    # Sheet 3: Monthly & Session Breakdown
    ws_bd = wb.create_sheet("Breakdowns")
    if not df_t.empty:
        ws_bd.append(["Session", "Trades", "Net PnL (USD)"])
        for sess, grp in df_t.groupby(df_t["session_name"].fillna("Unknown")):
            ws_bd.append([str(sess), int(len(grp)), round(float(grp["net_pnl_usd"].sum()), 2)])
        ws_bd.append([])
        ws_bd.append(["Month", "Trades", "Net PnL (USD)"])
        dt = pd.to_datetime(df_t["exit_time_utc"], utc=True)
        for m, grp in df_t.groupby(dt.dt.strftime("%Y-%m")):
            ws_bd.append([str(m), int(len(grp)), round(float(grp["net_pnl_usd"].sum()), 2)])

    # Sheet 4: Execution Assumptions
    ws_cfg = wb.create_sheet("Audit_Config")
    for k, v in assumptions.items():
        ws_cfg.append([k, str(v)])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_backtest_pdf_bytes(
    run_row: dict[str, Any],
    trades: Sequence[dict[str, Any]],
) -> bytes:
    """Generate formatted PDF research report using ReportLab."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, title=f"Backtest Report {run_row['backtest_id']}")
    styles = getSampleStyleSheet()
    story: list[Any] = []

    metrics = json.loads(run_row["metrics_json"])
    assumptions = json.loads(run_row["execution_assumptions_json"])

    story.append(Paragraph("AI Trading Research Lab — Backtest Report", styles["Title"]))
    story.append(
        Paragraph(
            f"Backtest: <b>{run_row['backtest_id']}</b> | {run_row['symbol']} {run_row['timeframe'].upper()} | "
            f"Strategy: {run_row['strategy_id']} v{run_row['strategy_version']}",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"Period: {run_row['dataset_start_utc'][:10]} to {run_row['dataset_end_utc'][:10]} | "
            f"Spread={assumptions.get('spread_pips')} pips | Comm=${assumptions.get('commission_per_lot')}/lot",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    metric_rows = [["Metric", "Value", "Metric", "Value"]]
    keys = [
        ("Total Trades", "total_trades"),
        ("Win Rate %", "win_rate_pct"),
        ("Net Profit ($)", "net_profit_usd"),
        ("Net Return %", "net_return_pct"),
        ("Profit Factor", "profit_factor"),
        ("Max Drawdown %", "max_drawdown_pct"),
        ("Expectancy ($)", "expectancy_usd"),
        ("Sharpe Ratio", "sharpe_ratio"),
    ]
    for i in range(0, len(keys), 2):
        k1, f1 = keys[i]
        k2, f2 = keys[i + 1]
        metric_rows.append([k1, str(metrics.get(f1)), k2, str(metrics.get(f2))])

    tbl = Table(metric_rows, colWidths=[130, 110, 130, 110])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2C2E39")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 14))

    if trades:
        story.append(Paragraph(f"Trade Log Sample (first {min(25, len(trades))} of {len(trades)} trades)", styles["Heading2"]))
        t_rows = [["Dir", "Entry Time", "Entry", "Exit", "Lots", "Net PnL ($)", "R", "Exit Reason"]]
        for t in trades[:25]:
            t_rows.append(
                [
                    str(t["direction"]).upper(),
                    str(t["entry_time_utc"])[:16],
                    f"{t['entry_price']}",
                    f"{t['exit_price']}",
                    f"{t['position_size_lots']}",
                    f"{t['net_pnl_usd']:+.2f}",
                    f"{t.get('r_multiple') or 0:+.2f}",
                    str(t.get("exit_reason", ""))[:24],
                ]
            )
        t_tbl = Table(t_rows, colWidths=[35, 90, 52, 52, 35, 62, 40, 115])
        t_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D8125B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ]
            )
        )
        story.append(t_tbl)

    doc.build(story)
    return buf.getvalue()


def export_prop_evaluation_pdf_bytes(sim: PropFirmSimulationResult) -> bytes:
    """Export Prop Firm evaluation simulation report as PDF."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, title=f"Prop Firm Evaluation {sim.profile_name}")
    styles = getSampleStyleSheet()
    story: list[Any] = [
        Paragraph("Prop Firm Evaluation Report", styles["Title"]),
        Paragraph(f"Profile: <b>{sim.profile_name}</b> | Status: <b>{sim.status}</b>", styles["Normal"]),
        Spacer(1, 10),
    ]
    rows = [
        ["Metric", "Value"],
        ["Starting Balance", f"${sim.starting_balance:,.2f}"],
        ["Final Balance", f"${sim.final_balance:,.2f}"],
        ["Net Profit", f"${sim.net_profit_usd:+,.2f} ({sim.profit_target_progress_pct:.1f}% of target)"],
        ["Trading Days / Trades", f"{sim.trading_days_count} days / {sim.total_trades_evaluated} trades"],
        ["Max Daily Loss / Max Overall DD", f"${sim.max_daily_loss_usd:,.2f} / ${sim.max_overall_dd_usd:,.2f}"],
        ["Violations (Daily / Overall / Other)", f"{sim.daily_violations} / {sim.overall_dd_violations} / {sim.other_violations}"],
    ]
    tbl = Table(rows, colWidths=[220, 260])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2C2E39")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ]
        )
    )
    story.append(tbl)
    doc.build(story)
    return buf.getvalue()
