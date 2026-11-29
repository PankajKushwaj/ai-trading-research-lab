from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config.settings import THEME
from src.strategy.indicators import enrich_market_data


def build_candlestick_replay_figure(
    df_candles: pd.DataFrame,
    trade: dict[str, Any] | None = None,
    replay_end_idx: int | None = None,
    show_smc: bool = True,
    show_sessions: bool = True,
    show_pdh_pdl: bool = True,
    title: str = "Historical Price Action & Trade Verification",
) -> tuple[go.Figure, pd.DataFrame]:
    """Build interactive Plotly candlestick chart with trade markers and causal SMC overlays."""
    if df_candles.empty:
        raise ValueError("Cannot render chart for empty candle slice.")

    enriched = enrich_market_data(df_candles.sort_values("timestamp").reset_index(drop=True))
    if replay_end_idx is not None:
        cutoff = max(1, min(len(enriched), int(replay_end_idx)))
        view = enriched.iloc[:cutoff].copy()
    else:
        view = enriched

    fig = go.Figure()

    # Optional session background highlights
    if show_sessions and "primary_session" in view.columns and len(view) > 1:
        sess_colors = {
            "London": "rgba(216, 18, 91, 0.06)",
            "New York": "rgba(22, 163, 74, 0.06)",
            "London-NY Overlap": "rgba(255, 255, 255, 0.07)",
        }
        prev_sess = None
        block_start = None
        for idx, row in view.iterrows():
            s = row["primary_session"]
            if s != prev_sess:
                if prev_sess in sess_colors and block_start is not None:
                    fig.add_vrect(
                        x0=block_start,
                        x1=row["timestamp"],
                        fillcolor=sess_colors[prev_sess],
                        layer="below",
                        line_width=0,
                    )
                block_start = row["timestamp"]
                prev_sess = s
        if prev_sess in sess_colors and block_start is not None:
            fig.add_vrect(
                x0=block_start,
                x1=view["timestamp"].iloc[-1],
                fillcolor=sess_colors[prev_sess],
                layer="below",
                line_width=0,
            )

    fig.add_trace(
        go.Candlestick(
            x=view["timestamp"],
            open=view["open"],
            high=view["high"],
            low=view["low"],
            close=view["close"],
            increasing_line_color=THEME["profit_green"],
            decreasing_line_color=THEME["loss_red"],
            name="OHLC",
        )
    )

    if show_pdh_pdl:
        for col, label, dash in (("pdh", "PDH", "dot"), ("pdl", "PDL", "dot")):
            if col in view.columns and view[col].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=view["timestamp"],
                        y=view[col],
                        mode="lines",
                        name=label,
                        line=dict(color=THEME["muted_text"], width=1, dash=dash),
                    )
                )

    if show_smc:
        # Support / Resistance levels
        for col, lbl, clr in (
            ("sr_support", "Support", THEME["profit_green"]),
            ("sr_resistance", "Resistance", THEME["loss_red"]),
        ):
            if col in view.columns and view[col].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=view["timestamp"],
                        y=view[col],
                        mode="lines",
                        name=lbl,
                        line=dict(color=clr, width=1, dash="dashdot"),
                        opacity=0.65,
                    )
                )

        # BOS / CHOCH markers
        for col, lbl, sym, clr, offset_col in (
            ("bos_bull", "BOS+", "triangle-up", THEME["profit_green"], "low"),
            ("bos_bear", "BOS-", "triangle-down", THEME["loss_red"], "high"),
            ("choch_bull", "CHOCH+", "star", THEME["profit_green"], "low"),
            ("choch_bear", "CHOCH-", "star", THEME["loss_red"], "high"),
            ("sweep_pdl_bull", "PDL Sweep", "diamond", THEME["primary_fuchsia"], "low"),
            ("sweep_pdh_bear", "PDH Sweep", "diamond", THEME["primary_fuchsia"], "high"),
        ):
            if col in view.columns:
                sub = view.loc[view[col].astype(bool)]
                if not sub.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=sub["timestamp"],
                            y=sub[offset_col],
                            mode="markers",
                            name=lbl,
                            marker=dict(symbol=sym, size=9, color=clr),
                        )
                    )

        # Order Block & FVG bands (latest active zone on displayed slice)
        for lo_c, hi_c, fill, lbl in (
            ("bull_ob_low", "bull_ob_high", "rgba(22, 163, 74, 0.14)", "Bull OB"),
            ("bear_ob_low", "bear_ob_high", "rgba(239, 68, 68, 0.14)", "Bear OB"),
            ("bull_fvg_low", "bull_fvg_high", "rgba(216, 18, 91, 0.12)", "Bull FVG"),
        ):
            if lo_c in view.columns and view[lo_c].notna().any():
                last_lo = float(view[lo_c].dropna().iloc[-1])
                last_hi = float(view[hi_c].dropna().iloc[-1])
                fig.add_hrect(y0=last_lo, y1=last_hi, fillcolor=fill, line_width=0, annotation_text=lbl)

    # Trade Entry, Exit, SL, and TP overlays
    if trade is not None:
        ent_ts = pd.Timestamp(trade["entry_time_utc"])
        ex_ts = pd.Timestamp(trade["exit_time_utc"])
        last_ts = pd.Timestamp(view["timestamp"].iloc[-1])

        if ent_ts <= last_ts:
            is_long = str(trade["direction"]).lower() == "long"
            fig.add_trace(
                go.Scatter(
                    x=[ent_ts],
                    y=[float(trade["entry_price"])],
                    mode="markers+text",
                    text=[f"ENTRY ({trade['direction'].upper()})"],
                    textposition="bottom center" if is_long else "top center",
                    marker=dict(
                        symbol="triangle-up" if is_long else "triangle-down",
                        size=14,
                        color=THEME["primary_fuchsia"],
                        line=dict(color=THEME["white"], width=1.5),
                    ),
                    name="Entry",
                )
            )
            # SL and TP horizontal lines spanning trade window
            x_end = min(ex_ts, last_ts) if ex_ts >= ent_ts else last_ts
            if trade.get("stop_loss") is not None:
                fig.add_shape(
                    type="line",
                    x0=ent_ts,
                    x1=x_end,
                    y0=float(trade["stop_loss"]),
                    y1=float(trade["stop_loss"]),
                    line=dict(color=THEME["loss_red"], width=1.8, dash="dash"),
                )
            if trade.get("take_profit") is not None:
                fig.add_shape(
                    type="line",
                    x0=ent_ts,
                    x1=x_end,
                    y0=float(trade["take_profit"]),
                    y1=float(trade["take_profit"]),
                    line=dict(color=THEME["profit_green"], width=1.8, dash="dash"),
                )

        if ex_ts <= last_ts:
            win = float(trade["net_pnl_usd"]) >= 0
            ex_clr = THEME["profit_green"] if win else THEME["loss_red"]
            fig.add_trace(
                go.Scatter(
                    x=[ex_ts],
                    y=[float(trade["exit_price"])],
                    mode="markers+text",
                    text=[f"EXIT (${float(trade['net_pnl_usd']):+,.2f})"],
                    textposition="top center",
                    marker=dict(symbol="x", size=13, color=ex_clr, line=dict(color=THEME["white"], width=1)),
                    name="Exit",
                )
            )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME["dark_grey"],
        plot_bgcolor=THEME["dark_grey"],
        xaxis_rangeslider_visible=False,
        height=540,
        title=title,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig, view


def build_monthly_heatmap(trades_df: pd.DataFrame) -> go.Figure:
    """Monthly Net P&L heatmap (Year x Month)."""
    fig = go.Figure()
    if trades_df.empty:
        return fig
    dt = pd.to_datetime(trades_df["exit_time_utc"], utc=True)
    tmp = trades_df.copy()
    tmp["year"] = dt.dt.year
    tmp["month"] = dt.dt.month
    piv = tmp.pivot_table(index="year", columns="month", values="net_pnl_usd", aggfunc="sum").fillna(0.0)
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    cols = [m for m in range(1, 13) if m in piv.columns]
    piv = piv[cols]
    x_labels = [month_names[m - 1] for m in cols]

    fig.add_trace(
        go.Heatmap(
            z=piv.values,
            x=x_labels,
            y=[str(y) for y in piv.index],
            colorscale=[[0.0, THEME["loss_red"]], [0.5, THEME["secondary_grey"]], [1.0, THEME["profit_green"]]],
            zmid=0.0,
            text=np.round(piv.values, 2),
            texttemplate="%{text}",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME["dark_grey"],
        plot_bgcolor=THEME["dark_grey"],
        height=300,
        title="Monthly Return Heatmap (USD)",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def build_distribution_figures(trades_df: pd.DataFrame) -> tuple[go.Figure, go.Figure, go.Figure]:
    """Return (Win/Loss PnL histogram, R-Multiple histogram, Trade Duration vs PnL scatter)."""
    fig_pnl = go.Figure()
    fig_r = go.Figure()
    fig_dur = go.Figure()
    if trades_df.empty:
        return fig_pnl, fig_r, fig_dur

    wins = trades_df.loc[trades_df["net_pnl_usd"] >= 0, "net_pnl_usd"]
    losses = trades_df.loc[trades_df["net_pnl_usd"] < 0, "net_pnl_usd"]
    fig_pnl.add_trace(go.Histogram(x=wins, name="Wins", marker_color=THEME["profit_green"]))
    fig_pnl.add_trace(go.Histogram(x=losses, name="Losses", marker_color=THEME["loss_red"]))
    fig_pnl.update_layout(
        barmode="overlay",
        template="plotly_dark",
        paper_bgcolor=THEME["dark_grey"],
        plot_bgcolor=THEME["dark_grey"],
        height=280,
        title="Win / Loss P&L Distribution ($)",
    )

    r_vals = trades_df["r_multiple"].dropna()
    if not r_vals.empty:
        fig_r.add_trace(go.Histogram(x=r_vals, name="R-Multiple", marker_color=THEME["primary_fuchsia"]))
    fig_r.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME["dark_grey"],
        plot_bgcolor=THEME["dark_grey"],
        height=280,
        title="R-Multiple Distribution",
    )

    if "duration_bars" in trades_df.columns:
        clrs = [THEME["profit_green"] if v >= 0 else THEME["loss_red"] for v in trades_df["net_pnl_usd"]]
        fig_dur.add_trace(
            go.Scatter(
                x=trades_df["duration_bars"],
                y=trades_df["net_pnl_usd"],
                mode="markers",
                marker=dict(color=clrs, size=8),
                name="Trades",
            )
        )
    fig_dur.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME["dark_grey"],
        plot_bgcolor=THEME["dark_grey"],
        height=280,
        title="Trade Duration (Bars) vs Net P&L ($)",
        xaxis_title="Duration (Bars)",
        yaxis_title="Net P&L ($)",
    )
    return fig_pnl, fig_r, fig_dur
